import { create } from 'zustand';
import { persist } from 'zustand/middleware';

// Milestones the user can complete during their workflow
export type OnboardingMilestone =
  | 'data_uploaded'
  | 'recipe_configured'
  | 'model_selected'
  | 'workflow_executed'
  | 'results_viewed';

const ALL_MILESTONES: OnboardingMilestone[] = [
  'data_uploaded',
  'recipe_configured',
  'model_selected',
  'workflow_executed',
  'results_viewed',
];

interface OnboardingState {
  hasSeenWizard: boolean;
  showWizard: boolean;
  currentStep: number;

  // Progress tracking
  completedMilestones: OnboardingMilestone[];

  // Tooltip first-visit dismissals
  dismissedTooltips: string[];

  // Actions
  setHasSeenWizard: (value: boolean) => void;
  openWizard: () => void;
  closeWizard: () => void;
  setStep: (step: number) => void;
  nextStep: () => void;
  prevStep: () => void;
  resetWizard: () => void;

  // Milestone actions
  completeMilestone: (milestone: OnboardingMilestone) => void;
  resetMilestones: () => void;

  // Tooltip actions
  dismissTooltip: (key: string) => void;
  resetTooltips: () => void;

  // Computed
  getProgressPercent: () => number;
}

// Descriptions carry no catalogue counts: the wizard adds the live step and
// model counts itself (components/ui/wizardCopy.ts) once the catalogues load.
export const WIZARD_STEPS = [
  {
    id: 'welcome',
    title: 'Welcome to py-tidymodels',
    description: 'Build, tune, and compare time series models with an intuitive workflow builder.',
  },
  {
    id: 'data',
    title: 'Step 1: Upload Your Data',
    description: 'Start by uploading a CSV file with your time series data. The system will automatically detect date columns and suggest target variables.',
  },
  {
    id: 'recipe',
    title: 'Step 2: Build Your Recipe',
    description: 'Create feature engineering pipelines from the preprocessing step library, including lag features, normalization, and encoding.',
  },
  {
    id: 'models',
    title: 'Step 3: Select Models',
    description: 'Choose from the model gallery, including ARIMA, Prophet, XGBoost, Random Forest, and more. Enable hyperparameter tuning for optimal performance.',
  },
  {
    id: 'execute',
    title: 'Step 4: Execute Workflow',
    description: 'Run your workflow with cross-validation. Monitor progress in real-time and export Python code for reproducibility.',
  },
  {
    id: 'results',
    title: 'Step 5: Analyze Results',
    description: 'Compare models with interactive charts, rank by custom metrics, and export results. Switch to the Dashboard for deep analysis.',
  },
];

export const useOnboardingStore = create<OnboardingState>()(
  persist(
    (set, get) => ({
      hasSeenWizard: false,
      showWizard: false,
      currentStep: 0,

      // Progress tracking
      completedMilestones: [],

      // Tooltip dismissals
      dismissedTooltips: [],

      setHasSeenWizard: (value: boolean) => set({ hasSeenWizard: value }),

      openWizard: () => set({ showWizard: true, currentStep: 0 }),

      closeWizard: () => {
        set({ showWizard: false, hasSeenWizard: true });
      },

      setStep: (step: number) => set({ currentStep: step }),

      nextStep: () => {
        const { currentStep } = get();
        if (currentStep < WIZARD_STEPS.length - 1) {
          set({ currentStep: currentStep + 1 });
        }
      },

      prevStep: () => {
        const { currentStep } = get();
        if (currentStep > 0) {
          set({ currentStep: currentStep - 1 });
        }
      },

      resetWizard: () => set({ hasSeenWizard: false, currentStep: 0 }),

      // Milestone actions
      completeMilestone: (milestone: OnboardingMilestone) => {
        const { completedMilestones } = get();
        if (!completedMilestones.includes(milestone)) {
          set({ completedMilestones: [...completedMilestones, milestone] });
        }
      },

      resetMilestones: () => set({ completedMilestones: [] }),

      // Tooltip actions
      dismissTooltip: (key: string) => {
        const { dismissedTooltips } = get();
        if (!dismissedTooltips.includes(key)) {
          set({ dismissedTooltips: [...dismissedTooltips, key] });
        }
      },

      resetTooltips: () => set({ dismissedTooltips: [] }),

      // Computed: percentage of milestones completed (0-100)
      getProgressPercent: () => {
        const { completedMilestones } = get();
        return Math.round((completedMilestones.length / ALL_MILESTONES.length) * 100);
      },
    }),
    {
      name: 'onboarding-storage',
      partialize: (state) => ({
        hasSeenWizard: state.hasSeenWizard,
        completedMilestones: state.completedMilestones,
        dismissedTooltips: state.dismissedTooltips,
      }),
    }
  )
);
