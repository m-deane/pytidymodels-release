import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';

const materializeLibraryTemplate = vi.fn();
vi.mock('../../../../api/templates', () => ({
  materializeLibraryTemplate: (request: unknown) => materializeLibraryTemplate(request),
}));

import { TemplateLibraryStatus } from '../TemplateLibraryStatus';

describe('TemplateLibraryStatus', () => {
  beforeEach(() => {
    materializeLibraryTemplate.mockReset();
  });

  it('shows the engines workflowset_from_template kept', async () => {
    materializeLibraryTemplate.mockResolvedValue({
      template_id: 'core_tabular',
      description: 'Core tabular',
      models: [
        { workflow_id: 'normalize_linear_reg', model_type: 'linear_reg', engine: 'sklearn' },
        { workflow_id: 'normalize_xgboost', model_type: 'boost_tree', engine: 'xgboost' },
      ],
      steps: ['StepNormalize'],
      skipped: ['core_tabular: skipping rule_fit because optional dependency imodels is not installed.'],
    });
    render(<TemplateLibraryStatus templateId="core-tabular" dateColumn={null} />);
    expect(await screen.findByTestId('template-library-status')).toHaveTextContent('linear_reg/sklearn');
    expect(screen.getByTestId('template-library-status')).toHaveTextContent('StepNormalize');
    expect(screen.getByTestId('template-library-status')).toHaveTextContent('skipping rule_fit');
    expect(materializeLibraryTemplate).toHaveBeenCalledWith({
      template_id: 'core_tabular',
      formula: 'y ~ .',
      date_col: undefined,
    });
  });

  it('does not call the library for a studio-only template', () => {
    render(<TemplateLibraryStatus templateId="baseline" dateColumn={null} />);
    expect(screen.queryByTestId('template-library-status')).not.toBeInTheDocument();
    expect(materializeLibraryTemplate).not.toHaveBeenCalled();
  });
});
