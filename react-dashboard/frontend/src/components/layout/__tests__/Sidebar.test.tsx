/**
 * Left-sidebar shell contract (UI redesign Phase 1b — roadmap 01 §3).
 *
 * Locks the navigation redesign so it cannot silently regress:
 *  - all 9 destinations (2 workflow + 1 exploration + 7 dashboard) are reachable;
 *  - the ONE active language: the active item carries aria-current="page" and the
 *    canonical active classes (--surface-2 fill + --accent-text label + accent bar),
 *    NEVER a white-on-emerald fill;
 *  - clicking an item drives the navigation store (store stays source of truth).
 */

import { describe, it, expect, beforeEach } from 'vitest';
import { render, screen, fireEvent, cleanup, within } from '@testing-library/react';
import '@testing-library/jest-dom';

import { Sidebar } from '../Sidebar';
import { useNavigationStore } from '../../../store/navigationStore';

function renderSidebar() {
  return render(<Sidebar collapsed={false} onToggleCollapsed={() => {}} />);
}

beforeEach(() => {
  cleanup();
  // Reset navigation store to the default landing before each test.
  useNavigationStore.setState({
    mainSection: 'workflow',
    workflowTab: 'data',
    dashboardTab: 'details',
  });
});

const ALL_DESTINATIONS = [
  'data',
  'build',
  'explore',
  'details',
  'comparison',
  'tuning',
  'whatif',
  'reconcile',
  'reports',
];

describe('Sidebar — reachability', () => {
  it('renders all 9 navigable destinations', () => {
    renderSidebar();
    for (const id of ALL_DESTINATIONS) {
      expect(document.querySelector(`[data-nav-id="${id}"]`)).toBeInTheDocument();
    }
  });

  it('groups items under WORKFLOW / EXPLORATION / DASHBOARD headers', () => {
    // VERNIER G4 room eyebrows: group headers carry static serial numbers in
    // the engraved serial-plate idiom (01 — Workflow / 02 — Exploration /
    // 03 — Dashboard). Decoration only — the wrapper stays aria-hidden.
    renderSidebar();
    expect(screen.getByText('01 — Workflow')).toBeInTheDocument();
    // H-P2-26: a single-item group no longer repeats its own row label as an
    // eyebrow, so Exploration (one item, now "Data Exploration") has none.
    expect(screen.queryByText('02 — Exploration')).not.toBeInTheDocument();
    expect(screen.getAllByText('Data Exploration').length).toBeGreaterThan(0);
    expect(screen.getByText('02 — Dashboard')).toBeInTheDocument();
  });
});

describe('Sidebar — one active language', () => {
  it('marks exactly the active item with aria-current="page"', () => {
    renderSidebar();
    const active = document.querySelectorAll('[aria-current="page"]');
    expect(active).toHaveLength(1);
    expect(active[0]).toHaveAttribute('data-nav-id', 'data');
  });

  it('active item uses --surface-2 fill + --accent-text label (never white-on-emerald)', () => {
    renderSidebar();
    const activeBtn = document.querySelector('[data-nav-id="data"]') as HTMLElement;
    const cls = activeBtn.className;
    expect(cls).toContain('bg-[var(--surface-2)]');
    expect(cls).toContain('text-[var(--accent-text)]');
    // The canonical hard rule: no white text on an emerald-500 fill anywhere.
    expect(cls).not.toContain('bg-emerald-500');
    expect(cls).not.toContain('text-white');
    expect(cls).not.toMatch(/bg-\[var\(--primary\)\][^]*text-white/);
  });

  it('renders a left accent bar driven by --primary on the active item', () => {
    renderSidebar();
    const activeBtn = document.querySelector('[data-nav-id="data"]') as HTMLElement;
    const bar = activeBtn.querySelector('span[aria-hidden="true"]') as HTMLElement;
    expect(bar.className).toContain('bg-[var(--primary)]');
    expect(bar.className).toContain('opacity-100');
  });
});

describe('Sidebar — drives the navigation store', () => {
  it('navigates across sections and tabs via the store', () => {
    renderSidebar();

    fireEvent.click(document.querySelector('[data-nav-id="comparison"]')!);
    expect(useNavigationStore.getState().mainSection).toBe('dashboard');
    expect(useNavigationStore.getState().dashboardTab).toBe('comparison');

    fireEvent.click(document.querySelector('[data-nav-id="explore"]')!);
    expect(useNavigationStore.getState().mainSection).toBe('exploration');

    fireEvent.click(document.querySelector('[data-nav-id="build"]')!);
    expect(useNavigationStore.getState().mainSection).toBe('workflow');
    expect(useNavigationStore.getState().workflowTab).toBe('build');
  });

  it('moves aria-current to the newly selected destination', () => {
    renderSidebar();
    fireEvent.click(document.querySelector('[data-nav-id="tuning"]')!);

    const active = document.querySelectorAll('[aria-current="page"]');
    expect(active).toHaveLength(1);
    expect(active[0]).toHaveAttribute('data-nav-id', 'tuning');
  });
});

describe('Sidebar — collapse toggle', () => {
  it('exposes an accessible collapse control', () => {
    render(<Sidebar collapsed={false} onToggleCollapsed={() => {}} />);
    const toggle = screen.getByRole('button', { name: /collapse sidebar/i });
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
  });

  it('hides the collapse control in drawer mode and shows full labels', () => {
    render(<Sidebar collapsed={false} onToggleCollapsed={() => {}} drawer />);
    expect(screen.queryByRole('button', { name: /collapse sidebar/i })).not.toBeInTheDocument();
    // every destination still present in drawer mode
    for (const id of ALL_DESTINATIONS) {
      expect(document.querySelector(`[data-nav-id="${id}"]`)).toBeInTheDocument();
    }
  });
});

describe('Sidebar — every item is labelled for assistive tech', () => {
  it('exposes an accessible name for each destination button', () => {
    renderSidebar();
    const nav = screen.getByRole('navigation', { name: /primary/i });
    // Each item ships a .sr-only label so it is named even when icon-only.
    // H-P2-26: "Explore" became "Data Exploration", so /data/i matches two rows.
    const dataBtn = within(nav).getByRole('button', { name: /^data(?! exploration)/i });
    expect(dataBtn).toHaveAccessibleName();
  });
});
