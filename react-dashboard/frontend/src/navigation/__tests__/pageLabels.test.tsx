/**
 * One name per page, in both shells (U10); a browser title per page (U26);
 * a section line on every page, sidebar numbers that do not skip, and a
 * notice for an address that names no page (U42).
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

import { describe, it, expect, beforeEach, vi } from 'vitest';
import { cleanup, render, renderHook, screen } from '@testing-library/react';
import '@testing-library/jest-dom';

import { Sidebar } from '../../components/layout/Sidebar';
import { groupEyebrowNumbers } from '../../components/layout/groupEyebrowNumbers';
import { PlateEyebrow } from '../../motion/PlateEyebrow';
import { SECTIONS } from '../../preview-orbital/sections';
import { hubUnknownAddressNotice } from '../../preview-orbital/variations/hub/useHubMode';
import { sectionSkeletonLabel } from '../../sectionSkeleton';
import { useToastStore } from '../../components/ui/toastStore';
import { DASHBOARD_TABS, useNavigationStore } from '../../store/navigationStore';
import { APP_NAME, PAGE_LABELS, documentTitle, pageKicker, type PageId } from '../pageLabels';
import { isKnownPath, locationToBreadcrumb, unknownAddressNotice } from '../routes';
import { useDocumentTitle } from '../useDocumentTitle';
import { useUnknownAddressNotice } from '../useUnknownAddressNotice';

const ALL_PAGES = Object.keys(PAGE_LABELS) as PageId[];

beforeEach(() => {
  cleanup();
  useNavigationStore.setState({ mainSection: 'workflow', workflowTab: 'data', dashboardTab: 'details' });
});

describe('one name per page in both shells (U10)', () => {
  it('the hub stations carry the registry name of their page', () => {
    expect(SECTIONS.map((s) => s.id).sort()).toEqual([...ALL_PAGES].sort());
    for (const section of SECTIONS) {
      expect(section.label).toBe(PAGE_LABELS[section.id]);
    }
  });

  it('the classic sidebar shows the same name for every page', () => {
    render(<Sidebar collapsed={false} onToggleCollapsed={() => {}} drawer />);
    const shown = Array.from(document.querySelectorAll('[data-nav-id] .nav-label-force')).map(
      (el) => el.textContent,
    );
    expect(shown.sort()).toEqual(SECTIONS.map((s) => s.label).sort());
  });

  it('a hub crumb never repeats the group name as the station name', () => {
    for (const section of SECTIONS) {
      expect(section.label).not.toBe(section.group);
    }
  });

  it('spells the hub group the way the Optimise station is spelled', () => {
    const groups = new Set(SECTIONS.map((s) => s.group as string));
    expect(groups.has('Analyse')).toBe(true);
    expect(groups.has('Analyze')).toBe(false);
  });

  it('breadcrumb and loading text use the registry name', () => {
    for (const tab of DASHBOARD_TABS) {
      const loc = { mainSection: 'dashboard' as const, workflowTab: 'data' as const, dashboardTab: tab };
      expect(locationToBreadcrumb(loc).tab).toBe(PAGE_LABELS[tab]);
      expect(sectionSkeletonLabel('dashboard', 'data', tab)).toBe(`Loading ${PAGE_LABELS[tab]}...`);
    }
    expect(sectionSkeletonLabel('workflow', 'build', 'details')).toBe('Loading Build & Execute...');
    expect(sectionSkeletonLabel('exploration', 'data', 'details')).toBe('Loading Data Exploration...');
  });
});

describe('browser title per page (U26)', () => {
  it('names the page, then the product', () => {
    expect(documentTitle('Model Comparison')).toBe('Model Comparison - py-tidymodels');
    expect(documentTitle(null)).toBe(APP_NAME);
    expect(documentTitle('  ')).toBe(APP_NAME);
  });

  it('follows the page shown', () => {
    const { rerender } = renderHook(({ label }) => useDocumentTitle(label), {
      initialProps: { label: PAGE_LABELS.comparison },
    });
    expect(document.title).toBe('Model Comparison - py-tidymodels');
    rerender({ label: PAGE_LABELS.forecast });
    expect(document.title).toBe('Forecast - py-tidymodels');
  });

  it('the page as served is not titled "frontend"', () => {
    const html = readFileSync(resolve(__dirname, '../../../index.html'), 'utf8');
    expect(html).toContain(`<title>${APP_NAME}</title>`);
  });
});

describe('section line on every page (U42)', () => {
  it('every dashboard tab has a "DASHBOARD / <name>" line', () => {
    for (const tab of DASHBOARD_TABS) {
      expect(pageKicker(tab)).toBe(`DASHBOARD / ${PAGE_LABELS[tab].toUpperCase()}`);
    }
  });

  it.each(['backtest', 'explain', 'optimise', 'experiments'])('renders the line on %s', (tab) => {
    render(<PlateEyebrow contentKey={tab} />);
    expect(screen.getByText(pageKicker(tab as PageId))).toBeInTheDocument();
  });

  it('renders nothing for a key that is not a page', () => {
    const { container } = render(<PlateEyebrow contentKey="leaderboard" />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe('sidebar group numbers (U42)', () => {
  it('numbers only the groups that show a heading, without a gap', () => {
    const numbers = groupEyebrowNumbers([
      { id: 'workflow', items: [1, 2] },
      { id: 'exploration', items: [1] },
      { id: 'dashboard', items: [1, 2, 3] },
      { id: 'recipes', items: [1] },
    ]);
    expect(numbers).toEqual({ workflow: '01', dashboard: '02' });
  });

  it('the rendered headings read 01 then 02', () => {
    render(<Sidebar collapsed={false} onToggleCollapsed={() => {}} />);
    expect(screen.getByText('01 — Workflow')).toBeInTheDocument();
    expect(screen.getByText('02 — Dashboard')).toBeInTheDocument();
    expect(screen.queryByText(/^03 —/)).not.toBeInTheDocument();
  });
});

describe('addresses that name no page (U42)', () => {
  it.each([
    '/',
    '/classic',
    '/orbital-app',
    '/workflow',
    '/workflow/build',
    '/exploration',
    '/feature-selection',
    '/recipes',
    '/dashboard',
    '/dashboard/details',
    '/dashboard/experiments',
    '/dashboard/leaderboard',
    '/dashboard/comparison/backtest',
    '/dashboard/details/shap',
  ])('%s is a known address', (path) => {
    expect(isKnownPath(path)).toBe(true);
  });

  it.each([
    '/dashboard/nonsense',
    '/nonsense-route',
    '/workflow/nonsense',
    '/dashboard/details/nonsense',
    '/exploration/extra',
    '/dashboard/details/shap/extra',
  ])('%s is not', (path) => {
    expect(isKnownPath(path)).toBe(false);
  });

  it('the notice says what happened and which page is shown', () => {
    expect(unknownAddressNotice('/dashboard/nonsense', 'Model Details')).toEqual({
      title: 'That page does not exist',
      message: 'The address /dashboard/nonsense does not match a page. Showing Model Details instead.',
    });
  });

  it('quotes only the start of a very long address', () => {
    const notice = unknownAddressNotice(`/${'x'.repeat(500)}`, 'Data');
    expect(notice.message.length).toBeLessThan(160);
    expect(notice.message).toContain('...');
  });

  it('the classic shell raises one notice that names the page on screen', () => {
    vi.useFakeTimers();
    try {
      useToastStore.getState().clearToasts();
      window.history.replaceState(null, '', '/dashboard/nonsense');
      // The route settles on the dashboard's current tab after the first render.
      const { rerender } = renderHook(() => useUnknownAddressNotice());
      useNavigationStore.setState({ mainSection: 'dashboard', dashboardTab: 'tuning' });
      rerender();
      vi.runAllTimers();
      const toasts = useToastStore.getState().toasts;
      expect(toasts).toHaveLength(1);
      expect(toasts[0].message).toBe(
        'The address /dashboard/nonsense does not match a page. Showing Tuning instead.',
      );
    } finally {
      vi.useRealTimers();
      window.history.replaceState(null, '', '/');
    }
  });

  it('a good address raises no notice', () => {
    vi.useFakeTimers();
    try {
      useToastStore.getState().clearToasts();
      window.history.replaceState(null, '', '/dashboard/tuning');
      renderHook(() => useUnknownAddressNotice());
      vi.runAllTimers();
      expect(useToastStore.getState().toasts).toHaveLength(0);
    } finally {
      vi.useRealTimers();
      window.history.replaceState(null, '', '/');
    }
  });

  it('the hub reports an unknown path or station, and nothing for a good address', () => {
    expect(hubUnknownAddressNotice('/', '')).toBeNull();
    expect(hubUnknownAddressNotice('/', '?section=forecast')).toBeNull();
    expect(hubUnknownAddressNotice('/', '?section=leaderboard')).toBeNull();
    expect(hubUnknownAddressNotice('/', '?section=bogus')?.message).toBe(
      'The address ?section=bogus does not match a page. Showing the Spatial Hub overview instead.',
    );
    expect(hubUnknownAddressNotice('/nonsense-route', '')?.message).toContain('/nonsense-route');
    // The quoted piece of the address is bounded.
    const long = hubUnknownAddressNotice('/', `?section=${'x'.repeat(500)}`);
    expect(long?.message.length).toBeLessThan(200);
  });
});
