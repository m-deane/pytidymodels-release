import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { CollapsiblePanel } from '../CollapsiblePanel';

function renderPanel(defaultOpen?: boolean, badge: React.ReactNode = <span>Top 3 by Test RMSE</span>) {
  return render(
    <CollapsiblePanel
      title="Model Selection"
      icon={<svg data-testid="icon" />}
      defaultOpen={defaultOpen}
      badge={badge}
    >
      <p>Panel body</p>
    </CollapsiblePanel>,
  );
}

describe('CollapsiblePanel', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('has a real button header that reports its state and names its region', () => {
    renderPanel(true);
    const header = screen.getByRole('button', { name: /Model Selection/ });
    expect(header.tagName).toBe('BUTTON');
    expect(header.getAttribute('type')).toBe('button');
    expect(header.getAttribute('aria-expanded')).toBe('true');
    const regionId = header.getAttribute('aria-controls');
    expect(regionId).toBeTruthy();
    const region = document.getElementById(regionId as string);
    expect(region?.textContent).toBe('Panel body');
    // The badge is shown in the header, beside the toggle rather than inside it.
    expect(screen.getByText('Top 3 by Test RMSE')).toBeTruthy();
    expect(header.textContent).not.toContain('Top 3 by Test RMSE');
  });

  it('starts closed when asked, and opens and closes on click', () => {
    renderPanel(false);
    const header = screen.getByRole('button', { name: /Model Selection/ });
    expect(header.getAttribute('aria-expanded')).toBe('false');
    expect(header.getAttribute('aria-controls')).toBeNull();
    expect(screen.queryByText('Panel body')).toBeNull();

    fireEvent.click(header);
    expect(header.getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByText('Panel body')).toBeTruthy();

    fireEvent.click(header);
    expect(header.getAttribute('aria-expanded')).toBe('false');
    expect(screen.queryByText('Panel body')).toBeNull();
  });

  it('is reached with Tab: no tabindex override and no div pretending to be a button', () => {
    const { container } = renderPanel(true);
    expect(container.querySelector('[role="button"]')).toBeNull();
    const header = screen.getByRole('button', { name: /Model Selection/ });
    expect(header.hasAttribute('tabindex')).toBe(false);
    header.focus();
    expect(document.activeElement).toBe(header);
  });

  it('keeps controls in the badge outside the toggle: they work without collapsing the panel', () => {
    // ModelComparisonTabNew passes selects and buttons ("Clear Selection",
    // "Export Coefficients") as the badge.
    const errors = vi.spyOn(console, 'error').mockImplementation(() => {});
    const onClear = vi.fn();
    renderPanel(
      true,
      <>
        <button type="button" onClick={onClear}>
          Clear Selection
        </button>
        <select aria-label="Aggregation metric" defaultValue="rmse">
          <option value="rmse">RMSE</option>
          <option value="mae">MAE</option>
        </select>
      </>,
    );
    const header = screen.getByRole('button', { name: /Model Selection/ });
    const clear = screen.getByRole('button', { name: 'Clear Selection' });
    const select = screen.getByRole('combobox', { name: 'Aggregation metric' });
    expect(header.contains(clear)).toBe(false);
    expect(header.contains(select)).toBe(false);

    fireEvent.click(clear);
    fireEvent.click(select);
    expect(onClear).toHaveBeenCalledTimes(1);
    expect(header.getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByText('Panel body')).toBeTruthy();
    // No "<button> cannot be a descendant of <button>" nesting warning.
    expect(errors.mock.calls.flat().join(' ')).not.toMatch(/descendant|validateDOMNesting/);
  });
});
