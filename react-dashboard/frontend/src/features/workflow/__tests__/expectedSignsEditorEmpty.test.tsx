import { render } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';

import { useWorkflowStore } from '../../../store/workflowStore';
import { ExpectedSignsEditor } from '../builder/ExpectedSignsEditor';

/**
 * Regression: with no file loaded, getAvailableColumns() returned a fresh `[]`
 * on every call, so ExpectedSignsEditor's store selector produced a new
 * snapshot each read and React threw "Maximum update depth exceeded". That
 * crashed the Spatial Hub Build panel when a station was opened before any
 * data was uploaded.
 */
describe('ExpectedSignsEditor with no data loaded', () => {
  beforeEach(() => {
    useWorkflowStore.getState().resetWorkflow();
  });

  it('getAvailableColumns returns the same empty array on every call', () => {
    const { getAvailableColumns } = useWorkflowStore.getState();
    expect(getAvailableColumns()).toHaveLength(0);
    expect(getAvailableColumns()).toBe(getAvailableColumns());
  });

  it('renders nothing instead of looping', () => {
    const { container } = render(<ExpectedSignsEditor />);
    expect(container.querySelector('[data-testid="expected-signs-editor"]')).toBeNull();
  });
});
