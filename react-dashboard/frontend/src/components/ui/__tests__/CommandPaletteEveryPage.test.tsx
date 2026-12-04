/**
 * U30: the classic command palette opens with Ctrl+K on every page and lists
 * every page, not only on Build & Execute.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';

import { PAGE_LABELS } from '../../../navigation/pageLabels';
import { SECTIONS } from '../../../preview-orbital/sections';
import { useNavigationStore } from '../../../store/navigationStore';
import { CommandPalette } from '../CommandPalette';
import { PAGE_COMMAND_ORDER, buildPageCommands } from '../pageCommands';

function pressCtrlK() {
  act(() => {
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', ctrlKey: true, bubbles: true }));
  });
}

beforeEach(() => {
  cleanup();
  // jsdom has no layout, so it does not implement scrollIntoView.
  Element.prototype.scrollIntoView = () => {};
  useNavigationStore.setState({ mainSection: 'dashboard', workflowTab: 'data', dashboardTab: 'details' });
});

describe('classic command palette', () => {
  it('has one command per page, named as the navigation names it', () => {
    expect([...PAGE_COMMAND_ORDER].sort()).toEqual(SECTIONS.map((s) => s.id).sort());
    expect(buildPageCommands().map((c) => c.title)).toEqual(
      PAGE_COMMAND_ORDER.map((page) => PAGE_LABELS[page]),
    );
  });

  it('opens on a dashboard page and lists every page', () => {
    render(<CommandPalette />);
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    pressCtrlK();
    const dialog = screen.getByRole('dialog', { name: 'Command palette' });
    const options = within(dialog).getAllByRole('option');
    expect(options).toHaveLength(17);
    const titles = options.map((o) => o.querySelector('span > span')?.textContent);
    expect(titles).toEqual(PAGE_COMMAND_ORDER.map((page) => PAGE_LABELS[page]));
    // Builder-only commands are not offered away from Build & Execute.
    expect(within(dialog).queryByText('Run workflow')).not.toBeInTheDocument();
  });

  it('opens the chosen page through the navigation store', async () => {
    render(<CommandPalette />);
    pressCtrlK();
    fireEvent.click(screen.getByRole('option', { name: /^Experiments/ }));
    await waitFor(() => expect(useNavigationStore.getState().dashboardTab).toBe('experiments'));
    expect(useNavigationStore.getState().mainSection).toBe('dashboard');
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();

    pressCtrlK();
    fireEvent.click(screen.getByRole('option', { name: /^Feature Selection/ }));
    await waitFor(() => expect(useNavigationStore.getState().mainSection).toBe('featureSelection'));
  });

  it('adds the builder commands on Build & Execute and keeps every page', () => {
    useNavigationStore.setState({ mainSection: 'workflow', workflowTab: 'build' });
    render(<CommandPalette />);
    pressCtrlK();
    const dialog = screen.getByRole('dialog', { name: 'Command palette' });
    expect(within(dialog).getByText('Run workflow')).toBeInTheDocument();
    expect(within(dialog).getByRole('option', { name: /^Model Comparison/ })).toBeInTheDocument();
  });
});
