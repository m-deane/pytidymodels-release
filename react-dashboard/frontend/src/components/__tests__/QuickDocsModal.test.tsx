import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { QuickDocsModal, DocsTriggerButton } from '../workflow/QuickDocsModal';

// ============================================================
// Mocks
// ============================================================

vi.mock('../../data/modelDefinitions', () => ({
  getModelDefinition: (type: string) => {
    if (type === 'linear_reg') {
      return {
        name: 'Linear Regression',
        description: 'Fits a linear model.',
        category: 'Linear',
        mode: 'regression',
        deprecated: false,
        deprecationMessage: undefined,
        defaultEngine: 'lm',
        engines: [
          { name: 'lm', package: 'sklearn', label: 'OLS' },
          { name: 'ridge', package: 'sklearn', label: 'Ridge' },
        ],
        params: [
          {
            name: 'penalty',
            type: 'number',
            default: 0.01,
            tunable: true,
            tuneRange: [0.001, 1],
            tuneScale: 'log',
            description: 'Regularisation penalty.',
          },
        ],
      };
    }
    if (type === 'deprecated_model') {
      return {
        name: 'Old Model',
        description: 'A deprecated model.',
        category: 'Legacy',
        mode: 'both',
        deprecated: true,
        deprecationMessage: 'Use new_model instead.',
        defaultEngine: 'old',
        engines: [{ name: 'old', package: 'pkg', label: 'Old' }],
        params: [],
      };
    }
    return null;
  },
}));

vi.mock('../../data/recipeSteps', () => ({
  getStepDefinition: (type: string) => {
    if (type === 'step_normalize') {
      return {
        name: 'Normalize',
        description: 'Z-score normalisation.',
        category: 'Normalization',
        supervised: false,
        disabled: false,
        params: [
          {
            name: 'columns',
            type: 'string',
            default: undefined,
            required: true,
            description: 'Columns to normalise.',
          },
        ],
        presets: [
          { name: 'all_numeric', description: 'Normalise all numeric predictors.' },
        ],
      };
    }
    return null;
  },
}));

vi.mock('../ui/Modal', () => ({
  Modal: ({ isOpen, onClose, title, children }: {
    isOpen: boolean;
    onClose: () => void;
    title: string;
    children: React.ReactNode;
  }) =>
    isOpen ? (
      <div data-testid="modal">
        <h2>{title}</h2>
        <button onClick={onClose}>Close</button>
        {children}
      </div>
    ) : null,
}));

vi.mock('../ui/Badge', () => ({
  Badge: ({ children }: { children: React.ReactNode }) => <span>{children}</span>,
}));

// ============================================================
// QuickDocsModal — model docs
// ============================================================

describe('QuickDocsModal — model', () => {
  it('renders model name in title', () => {
    render(
      <QuickDocsModal type="model" itemType="linear_reg" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('Linear Regression')).toBeTruthy();
  });

  it('shows itemType moniker', () => {
    render(
      <QuickDocsModal type="model" itemType="linear_reg" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('linear_reg')).toBeTruthy();
  });

  it('renders description', () => {
    render(
      <QuickDocsModal type="model" itemType="linear_reg" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('Fits a linear model.')).toBeTruthy();
  });

  it('renders engines table with 2 rows', () => {
    render(
      <QuickDocsModal type="model" itemType="linear_reg" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('lm')).toBeTruthy();
    expect(screen.getByText('ridge')).toBeTruthy();
  });

  it('shows default badge on default engine', () => {
    render(
      <QuickDocsModal type="model" itemType="linear_reg" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('default')).toBeTruthy();
  });

  it('renders parameter name', () => {
    render(
      <QuickDocsModal type="model" itemType="linear_reg" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('penalty')).toBeTruthy();
  });

  it('shows tunable badge on tunable param', () => {
    render(
      <QuickDocsModal type="model" itemType="linear_reg" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('tunable')).toBeTruthy();
  });

  it('shows tuning range', () => {
    render(
      <QuickDocsModal type="model" itemType="linear_reg" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText(/\[0\.001,\s*1\]/)).toBeTruthy();
  });

  it('shows log scale annotation', () => {
    render(
      <QuickDocsModal type="model" itemType="linear_reg" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('(log)')).toBeTruthy();
  });

  it('shows deprecated badge for deprecated model', () => {
    render(
      <QuickDocsModal type="model" itemType="deprecated_model" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('Deprecated')).toBeTruthy();
  });

  it('shows deprecation message', () => {
    render(
      <QuickDocsModal type="model" itemType="deprecated_model" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('Use new_model instead.')).toBeTruthy();
  });

  it('shows "no params" message for model with empty params', () => {
    render(
      <QuickDocsModal type="model" itemType="deprecated_model" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('No configurable parameters.')).toBeTruthy();
  });

  it('shows not-found message for unknown model', () => {
    render(
      <QuickDocsModal type="model" itemType="unknown_model" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText(/No documentation found/)).toBeTruthy();
  });

  it('does not render when isOpen=false', () => {
    render(
      <QuickDocsModal type="model" itemType="linear_reg" isOpen={false} onClose={vi.fn()} />
    );
    expect(screen.queryByTestId('modal')).toBeNull();
  });

  it('calls onClose when Close button clicked', () => {
    const onClose = vi.fn();
    render(
      <QuickDocsModal type="model" itemType="linear_reg" isOpen onClose={onClose} />
    );
    fireEvent.click(screen.getByText('Close'));
    expect(onClose).toHaveBeenCalledOnce();
  });
});

// ============================================================
// QuickDocsModal — step docs
// ============================================================

describe('QuickDocsModal — step', () => {
  it('renders step name in title', () => {
    render(
      <QuickDocsModal type="step" itemType="step_normalize" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('Normalize')).toBeTruthy();
  });

  it('renders step description', () => {
    render(
      <QuickDocsModal type="step" itemType="step_normalize" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('Z-score normalisation.')).toBeTruthy();
  });

  it('renders a "When to use" guidance block derived from the category (QW2)', () => {
    render(
      <QuickDocsModal type="step" itemType="step_normalize" isOpen onClose={vi.fn()} />
    );
    // Normalization category → scale-sensitive-models guidance line.
    expect(screen.getByTestId('step-when-to-use')).toBeTruthy();
    expect(screen.getByText('When to use')).toBeTruthy();
    expect(screen.getByText(/common scale/i)).toBeTruthy();
  });

  it('shows required badge on required param', () => {
    render(
      <QuickDocsModal type="step" itemType="step_normalize" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('required')).toBeTruthy();
  });

  it('renders preset section', () => {
    render(
      <QuickDocsModal type="step" itemType="step_normalize" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText('all_numeric')).toBeTruthy();
    expect(screen.getByText('Normalise all numeric predictors.')).toBeTruthy();
  });

  it('shows not-found message for unknown step', () => {
    render(
      <QuickDocsModal type="step" itemType="step_unknown" isOpen onClose={vi.fn()} />
    );
    expect(screen.getByText(/No documentation found/)).toBeTruthy();
  });
});

// ============================================================
// DocsTriggerButton
// ============================================================

describe('DocsTriggerButton', () => {
  it('renders BookOpen icon button', () => {
    const onOpen = vi.fn();
    render(
      <DocsTriggerButton
        type="model"
        itemType="linear_reg"
        itemName="Linear Regression"
        onOpen={onOpen}
      />
    );
    const btn = screen.getByRole('button');
    expect(btn).toBeTruthy();
  });

  it('calls onOpen with correct args on click', () => {
    const onOpen = vi.fn();
    render(
      <DocsTriggerButton
        type="model"
        itemType="linear_reg"
        itemName="Linear Regression"
        onOpen={onOpen}
      />
    );
    fireEvent.click(screen.getByRole('button'));
    expect(onOpen).toHaveBeenCalledWith('model', 'linear_reg');
  });

  it('stops event propagation on click', () => {
    const onOpen = vi.fn();
    const parentClick = vi.fn();
    render(
      <div onClick={parentClick}>
        <DocsTriggerButton
          type="step"
          itemType="step_normalize"
          itemName="Normalize"
          onOpen={onOpen}
        />
      </div>
    );
    fireEvent.click(screen.getByRole('button'));
    expect(onOpen).toHaveBeenCalledOnce();
    expect(parentClick).not.toHaveBeenCalled();
  });

  it('applies aria-label with item name', () => {
    render(
      <DocsTriggerButton
        type="model"
        itemType="linear_reg"
        itemName="Linear Regression"
        onOpen={vi.fn()}
      />
    );
    expect(screen.getByLabelText(/Linear Regression/)).toBeTruthy();
  });
});
