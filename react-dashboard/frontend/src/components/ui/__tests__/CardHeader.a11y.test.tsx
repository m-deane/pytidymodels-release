/**
 * CardHeader: a header that opens and closes its card is reachable and
 * operable from the keyboard and reports its state.
 */
import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, cleanup, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

import { CardHeader } from '../Card';

afterEach(cleanup);

describe('CardHeader', () => {
  it('renders an expandable header as a real button with aria-expanded', () => {
    const onClick = vi.fn();
    const { rerender } = render(
      <CardHeader onClick={onClick} expanded>
        <span>Model Information</span>
      </CardHeader>,
    );
    const button = screen.getByRole('button', { name: 'Model Information' });
    expect(button.tagName).toBe('BUTTON');
    expect(button).toHaveAttribute('type', 'button');
    expect(button).toHaveAttribute('aria-expanded', 'true');
    fireEvent.click(button);
    expect(onClick).toHaveBeenCalledTimes(1);

    rerender(
      <CardHeader onClick={onClick} expanded={false}>
        <span>Model Information</span>
      </CardHeader>,
    );
    expect(screen.getByRole('button', { name: 'Model Information' })).toHaveAttribute(
      'aria-expanded',
      'false',
    );
  });

  it('keeps header actions outside the toggle button', () => {
    const onToggle = vi.fn();
    const onExport = vi.fn();
    render(
      <CardHeader
        onClick={onToggle}
        expanded
        actions={
          <button type="button" onClick={onExport}>
            Export
          </button>
        }
      >
        <span>Model Coefficients</span>
      </CardHeader>,
    );
    const toggle = screen.getByRole('button', { name: 'Model Coefficients' });
    const exportButton = screen.getByRole('button', { name: 'Export' });
    expect(toggle.contains(exportButton)).toBe(false);
    fireEvent.click(exportButton);
    expect(onExport).toHaveBeenCalledTimes(1);
    expect(onToggle).not.toHaveBeenCalled();
  });

  it('makes a clickable header without a state focusable and answers Enter and Space', () => {
    const onClick = vi.fn();
    render(
      <CardHeader onClick={onClick}>
        <span>Export</span>
        <input aria-label="File name" />
      </CardHeader>,
    );
    const header = screen.getByRole('button', { name: /Export/ });
    expect(header).toHaveAttribute('tabindex', '0');
    fireEvent.keyDown(header, { key: 'Enter' });
    fireEvent.keyDown(header, { key: ' ' });
    expect(onClick).toHaveBeenCalledTimes(2);
    // Keys typed in a control inside the header are that control's own.
    fireEvent.keyDown(screen.getByLabelText('File name'), { key: ' ' });
    expect(onClick).toHaveBeenCalledTimes(2);
  });

  it('leaves a header with no onClick as plain content', () => {
    render(
      <CardHeader>
        <span>Title</span>
      </CardHeader>,
    );
    expect(screen.queryByRole('button')).toBeNull();
  });
});
