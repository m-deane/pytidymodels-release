/**
 * Library — the Step Library catalog (search + category index + step list).
 *
 * The Library is rendered INSIDE StepLibraryPalette — the panel opened from
 * the studio toolbar's "+ Add step" button and docked beside the pipeline when
 * the studio is wide enough. It owns the search, the category index/scroll-spy,
 * the Recommend panel and the recents strip, and the step list is its own
 * scroll container. The list's height comes from `--step-library-list-max-h`
 * (set by the palette for its docked and stacked layouts; 60vh otherwise).
 *
 * LAYOUT (institutional "index rail + scrolling list"): a sticky, dense category
 * index rail (all 11 categories visible at once, with live filtered counts and
 * scroll-spy highlight) sits beside ONE continuous scroll container that always
 * renders every category as a labelled, sticky-headed section. Clicking a rail
 * entry SCROLLS its section into view (it does not filter the list away); search
 * filters the list in place and the rail counts follow. Clicking a step calls
 * `onInsert(step.type)` (wired by the shell to addStepAtStage → insert at the
 * correct pipeline stage).
 *
 * DEPENDENCY DIRECTION: this zone reads from leaf modules (./stepPresentation) +
 * the catalog (data/recipeSteps) + ui components. It must NEVER import from
 * UnifiedWorkflowBuilder.tsx — that would create an import cycle.
 */
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type RefObject,
} from 'react';
import { Layers, Search, Plus, X } from 'lucide-react';

import { Card, CardHeader, CardContent } from '../../../components/ui/Card';
import { Badge } from '../../../components/ui/Badge';
import {
  QuickDocsModal,
  DocsTriggerButton,
} from '../../../components/workflow/QuickDocsModal';
import {
  STEP_CATEGORIES,
  ALL_STEPS,
  SUBGROUPED_CATEGORIES,
  getStepDefinition,
  type StepDefinition,
} from '../../../data/recipeSteps';

import { useScopedWorkflowStore } from '../../../store/workflowStoreContext';

import type { InsertStepOverrides, LibraryProps } from './types';
import { groupStepsBySubgroup } from './stepPresentation';
import { useRecipeStateContext } from './RecipeStateContext';
import { RecommendPanel } from './RecommendPanel';
import { FeatureSelectionCatalogue } from './FeatureSelectionCatalogue';

/**
 * Local quick-docs selection (self-contained so the docs button works alone).
 * The DocsTriggerButton `onOpen` callback is typed `(type: 'model' | 'step', …)`,
 * so the union is kept even though this Library only ever opens `'step'` docs.
 */
type QuickDocsSelection = { type: 'model' | 'step'; itemType: string } | null;

type QuickDocsOpen = (type: 'model' | 'step', itemType: string) => void;

/** Max number of recently-inserted steps to keep in the session-local strip. */
const MAX_RECENTS = 6;

/**
 * Single source for a step's filtered visibility — the (already-lowercased)
 * search query matched, case-insensitively, against the step's:
 *   • name            (human label, e.g. "Lag Features")
 *   • type            (snake_case id, e.g. "step_lag")
 *   • description      (the one/two-line summary)
 *   • category         (so "missing" finds every Imputation step, "encode"
 *                       every Encoding step, etc.)
 *   • subgroup         (the intra-category facet label, e.g. "Lags & windows" —
 *                       stamped on every step for free, zero data to maintain)
 *   • keywords         (curated synonyms/aliases from STEP_KEYWORDS, so
 *                       "standardize"/"zscore" → step_normalize, "one-hot" →
 *                       step_dummy, "missing"/"nan" → the imputers, …)
 *
 * Extracted so the rail counts, the section render and the empty state all share
 * ONE predicate. The query is lowercased once by the caller (`search`); every
 * field compared here is lowercased too, so matching is case-insensitive.
 */
function matchesSearch(step: StepDefinition, search: string): boolean {
  if (!search) return true;
  if (step.name.toLowerCase().includes(search)) return true;
  if (step.type.toLowerCase().includes(search)) return true;
  if (step.description.toLowerCase().includes(search)) return true;
  if (step.category.toLowerCase().includes(search)) return true;
  if (step.subgroup && step.subgroup.toLowerCase().includes(search)) return true;
  if (step.keywords && step.keywords.some((kw) => kw.toLowerCase().includes(search)))
    return true;
  return false;
}

/**
 * Scroll-spy: one IntersectionObserver over the registered section elements,
 * returning the name of the category section currently nearest the top of the
 * scroller. Drives the rail's active-row highlight. `rootMargin` biases the
 * intersection window toward the top third so the "active" section is the one
 * the reader is actually looking at, not the one merely peeking into view.
 */
function useScrollSpy(
  scrollerRef: RefObject<HTMLElement | null>,
  sectionRefs: RefObject<Map<string, HTMLElement>>,
  deps: unknown[],
): string | null {
  const [activeCategory, setActiveCategory] = useState<string | null>(null);

  useEffect(() => {
    const root = scrollerRef.current;
    const sections = sectionRefs.current;
    if (!root || !sections || sections.size === 0) return;
    // Degrade gracefully where IntersectionObserver is unavailable (SSR / older
    // runtimes / jsdom): the rail still jumps via click, just without scroll-spy.
    if (typeof IntersectionObserver === 'undefined') return;

    const visibility = new Map<string, number>();
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          const name = (entry.target as HTMLElement).dataset.cat;
          if (name) visibility.set(name, entry.intersectionRatio);
        }
        let best: string | null = null;
        let bestRatio = 0;
        for (const [name, ratio] of visibility) {
          if (ratio > bestRatio) {
            best = name;
            bestRatio = ratio;
          }
        }
        // Reset to null when nothing is in view (e.g. the active category was
        // filtered out by search) so the rail doesn't keep aria-current on a
        // gone row.
        setActiveCategory(best);
      },
      { root, rootMargin: '0px 0px -70% 0px', threshold: [0, 0.1, 0.5, 1] },
    );

    for (const el of sections.values()) observer.observe(el);
    return () => observer.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);

  return activeCategory;
}

/**
 * StepCard — the single dense insert button used by BOTH the flat and
 * sub-grouped lists (uniform density, one scanning rhythm). One card per row so
 * the name (single line) and description (up to two lines) read clearly: `p-2
 * pr-7`, `Plus w-3.5`, hover/disabled handling, and the absolutely-positioned
 * docs trigger.
 */
function StepCard({
  step,
  onInsert,
  onDocs,
}: {
  step: StepDefinition;
  onInsert: (type: string) => void;
  onDocs: QuickDocsOpen;
}): React.JSX.Element {
  return (
    <div className="relative">
      <button
        onClick={() => onInsert(step.type)}
        disabled={step.disabled}
        title={step.disabled ? 'Not available in current backend version' : undefined}
        className={`w-full flex items-center gap-2 p-2 pr-7 rounded text-left transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] group ${
          step.disabled
            ? 'opacity-50 cursor-not-allowed bg-[var(--bg-tertiary)]'
            : 'bg-[var(--bg-tertiary)] hover:bg-[var(--bg-hover)]'
        }`}
        aria-label={
          step.disabled
            ? `${step.name} — not available in current backend version`
            : `Add ${step.name} step: ${step.description}`
        }
        aria-disabled={step.disabled}
      >
        <Plus className="w-3.5 h-3.5 mt-0.5 text-[var(--accent-text)] group-hover:scale-110 transition-transform duration-[var(--motion-fast)] ease-[var(--ease-standard)] flex-shrink-0 self-start" />
        <div className="flex-1 min-w-0">
          <p className="text-xs font-medium text-[var(--text-primary)] truncate">{step.name}</p>
          <p className="text-xs leading-snug text-[var(--text-muted)] line-clamp-2">{step.description}</p>
        </div>
      </button>
      <div className="absolute top-1 right-1">
        <DocsTriggerButton
          type="step"
          itemType={step.type}
          itemName={step.name}
          onOpen={onDocs}
        />
      </div>
    </div>
  );
}

/** A single-column list of StepCards (one step per row, so the name + description
 * read clearly) — the shared body of both the flat and sub-grouped paths. */
function StepGrid({
  steps,
  onInsert,
  onDocs,
}: {
  steps: StepDefinition[];
  onInsert: (type: string) => void;
  onDocs: QuickDocsOpen;
}): React.JSX.Element {
  return (
    <div className="flex flex-col gap-1.5">
      {steps.map((step) => (
        <StepCard key={step.type} step={step} onInsert={onInsert} onDocs={onDocs} />
      ))}
    </div>
  );
}

export function Library({
  onInsert,
  activeStageHint,
  recommendRequest,
  compact = false,
}: LibraryProps): React.JSX.Element {
  // Local control state — search query, recently-inserted types (session-local),
  // and the quick-docs modal selection.
  const [stepSearch, setStepSearch] = useState('');
  const [recents, setRecents] = useState<string[]>([]);
  const [quickDocs, setQuickDocs] = useState<QuickDocsSelection>(null);

  // The ONE scroll container + the live map of section elements (per category)
  // that the scroll-spy observes and `scrollToCategory` jumps to.
  const scrollerRef = useRef<HTMLDivElement>(null);
  const sectionRefs = useRef<Map<string, HTMLElement>>(new Map());
  const searchRef = useRef<HTMLInputElement>(null);

  // Inputs for the "Recommend steps" engine: the loaded dataset + assigned
  // outcome come from the shared recipe context (dataConfig), and the first
  // configured model's parsnip type comes straight off the workflow store. The
  // Library only READS the store here — it never writes it — so there is no
  // import-cycle risk (cf. the dependency-direction note in the file header).
  const { dataConfig } = useRecipeStateContext();
  const firstModelType = useScopedWorkflowStore((s) => s.models[0]?.type ?? null);

  const search = stepSearch.toLowerCase();

  // Per-category visible steps (search-filtered), computed once and reused by the
  // rail counts, the section render and the global empty-state check.
  const visibleByCategory = useMemo(() => {
    const map = new Map<string, StepDefinition[]>();
    for (const category of STEP_CATEGORIES) {
      const steps = ALL_STEPS.filter(
        (step) => step.category === category.name && matchesSearch(step, search),
      );
      map.set(category.name, steps);
    }
    return map;
  }, [search]);

  const filteredCount = useMemo(
    () => ALL_STEPS.filter((step) => matchesSearch(step, search)).length,
    [search],
  );

  const onDocs = useCallback<QuickDocsOpen>((type, itemType) => {
    setQuickDocs({ type, itemType });
  }, []);

  // Wrap insertion to push the step onto the recents strip (most-recent-first,
  // de-duplicated, capped). Session-local — no store change.
  const handleInsert = useCallback(
    (type: string, overrides?: InsertStepOverrides) => {
      onInsert(type, overrides);
      setRecents((prev) => [type, ...prev.filter((t) => t !== type)].slice(0, MAX_RECENTS));
    },
    [onInsert],
  );

  const registerSection = useCallback((name: string, el: HTMLElement | null) => {
    if (el) sectionRefs.current.set(name, el);
    else sectionRefs.current.delete(name);
  }, []);

  const scrollToCategory = useCallback((name: string) => {
    const el = sectionRefs.current.get(name);
    el?.scrollIntoView?.({ behavior: 'smooth', block: 'start' });
  }, []);

  const activeCategory = useScrollSpy(scrollerRef, sectionRefs, [search]);

  // Global focus hotkey: `/` (when not typing in a field) focuses the search
  // input without stealing focus from the canvas on mount. NB: we deliberately
  // do NOT bind ⌘/Ctrl-K here — that chord is owned app-wide by the Command
  // Palette, and binding it again caused a focus war in studio mode.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      const typing = tag === 'INPUT' || tag === 'TEXTAREA' || target?.isContentEditable;
      const isSlash = e.key === '/' && !typing;
      if (isSlash) {
        e.preventDefault();
        searchRef.current?.focus();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // Search input ergonomics: Escape clears; Enter inserts when exactly one step
  // is visible across the whole catalog.
  const onSearchKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLInputElement>) => {
      if (e.key === 'Escape') {
        setStepSearch('');
        return;
      }
      if (e.key === 'Enter') {
        const visible = ALL_STEPS.filter(
          (step) => matchesSearch(step, search) && !step.disabled,
        );
        if (visible.length === 1) {
          e.preventDefault();
          handleInsert(visible[0].type);
        }
      }
    },
    [search, handleInsert],
  );

  // Resolve recents → catalog definitions (skip any unknown / stale ids).
  const recentSteps = useMemo(
    () =>
      recents
        .map((type) => getStepDefinition(type))
        .filter((s): s is StepDefinition => !!s),
    [recents],
  );

  return (
    <Card>
      {/* A compact (docked) library is height-critical: the panel around it is
          already labelled "Step library", so the title bar is dropped there and
          the step list gets its rows. */}
      {!compact && (
        <CardHeader>
          <Layers className="w-5 h-5" />
          Step Library
          <Badge variant="info" size="sm" className="ml-auto">
            {filteredCount === ALL_STEPS.length
              ? `${ALL_STEPS.length} steps`
              : `${filteredCount} / ${ALL_STEPS.length}`}
          </Badge>
        </CardHeader>
      )}
      <CardContent className="flex flex-col gap-3 min-h-0">
        {/* Optional, additive: tell SR users which stage the inserted step will
            land in, when the shell passes a hint. Never gates anything. */}
        {activeStageHint && (
          <p className="sr-only" role="note" aria-live="polite">
            Showing steps for the {activeStageHint} stage.
          </p>
        )}

        {/* E8pointer: this toolbar sits ABOVE the step-list scroller as a plain
            flex sibling (not a descendant of `scrollerRef`'s own `overflow-y-auto`
            box below), so `position: sticky` here had no local scrollport to pin
            against — it fell back to the PAGE's scrollport instead. That made it
            float, pinned at `z-10`, over whatever had scrolled beneath it as the
            user scrolled the whole Build page (not just this list), intercepting
            clicks meant for the catalog's "Add <step>" buttons at common scroll
            positions (e.g. 1440x900 — reported via Playwright's "element
            intercepts pointer events" actionability check). It is already
            permanently visible above the scroller in normal flow (the scroller
            has its own independent `overflow-y-auto`), so dropping `sticky`
            removes the erroneous page-level pin without losing that visibility. */}
        <div className="-mx-1 px-1 pt-1 pb-2 bg-[var(--bg-primary)]">
          <div className="relative">
            <Search
              className="absolute left-3 top-1/2 -translate-y-1/2 w-5 h-5 text-[var(--text-muted)] pointer-events-none"
              aria-hidden="true"
            />
            <input
              ref={searchRef}
              type="text"
              placeholder="Search steps by name, keyword, or category…  ( / )"
              value={stepSearch}
              onChange={(e) => setStepSearch(e.target.value)}
              onKeyDown={onSearchKeyDown}
              className="w-full pl-11 pr-10 py-3 text-sm rounded-lg bg-[var(--bg-tertiary)] border border-[var(--border-secondary)] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none focus:border-[var(--primary)] focus:ring-1 focus:ring-[color-mix(in_srgb,var(--primary)_30%,transparent)]"
              aria-label="Search preprocessing steps"
              aria-describedby="library-search-status"
            />
            {/* Clear button — visible only when there is a query. Resets the
                filter and returns focus to the input so keyboard users can keep
                typing. */}
            {stepSearch && (
              <button
                type="button"
                onClick={() => {
                  setStepSearch('');
                  searchRef.current?.focus();
                }}
                aria-label="Clear search"
                title="Clear search"
                className="absolute right-2 top-1/2 -translate-y-1/2 inline-flex items-center justify-center w-6 h-6 rounded-md text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
              >
                <X className="w-4 h-4" />
              </button>
            )}
          </div>
          {/* SR-only live region announcing the current result count, so screen
              reader users hear how many steps match as they type. */}
          <p id="library-search-status" className="sr-only" role="status" aria-live="polite">
            {stepSearch
              ? `${filteredCount} step${filteredCount === 1 ? '' : 's'} match "${stepSearch}".`
              : `${ALL_STEPS.length} steps available.`}
          </p>
        </div>

        {/* Data-driven "Recommend steps" affordance — surfaces the backend rule
            engine's tiered suggestions and one-click-inserts them via the same
            handleInsert path the catalog cards use. Additive: it never gates the
            search or the manual step list below it. */}
        <FeatureSelectionCatalogue onInsert={handleInsert} />

        <RecommendPanel
          onInsert={handleInsert}
          datasetId={dataConfig.selectedFileId}
          outcome={dataConfig.outcomeColumn}
          modelType={firstModelType}
          openRequest={recommendRequest}
        />

        {/* Recently-used strip — only when there is at least one recent insert. */}
        {recentSteps.length > 0 && (
          <div className="flex items-center gap-1.5 overflow-x-auto pb-1 -mb-1">
            <span className="text-xs uppercase tracking-wide text-[var(--text-muted)] shrink-0">
              Recent
            </span>
            {recentSteps.map((step) => (
              <button
                key={step.type}
                type="button"
                onClick={() => handleInsert(step.type)}
                disabled={step.disabled}
                title={`Add ${step.name}`}
                className="shrink-0 inline-flex items-center gap-1 px-2 py-1 rounded-md text-xs bg-[var(--bg-tertiary)] border border-[var(--border-secondary)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)] disabled:opacity-50 disabled:cursor-not-allowed transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
                aria-label={`Add ${step.name} step`}
              >
                <Plus className="w-3 h-3 text-[var(--accent-text)]" />
                {step.name}
              </button>
            ))}
          </div>
        )}

        {/* < md, or a compact (docked) library: horizontal scroll-spy chip
            strip (the rail collapses below). */}
        <nav
          aria-label="Jump to step category"
          data-testid="library-category-chips"
          className={`${compact ? 'flex' : 'md:hidden flex'} gap-1 overflow-x-auto pb-1 -mb-1`}
        >
          {STEP_CATEGORIES.map((category) => {
            const count = visibleByCategory.get(category.name)?.length ?? 0;
            const active = activeCategory === category.name;
            return (
              <button
                key={category.name}
                type="button"
                onClick={() => scrollToCategory(category.name)}
                disabled={count === 0}
                className={`shrink-0 flex items-center gap-1.5 px-2 py-1.5 rounded-md text-xs transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)] ${
                  active
                    ? 'bg-[color-mix(in_srgb,var(--primary)_14%,transparent)] text-[var(--text-primary)] font-medium'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]'
                } ${count === 0 ? 'opacity-40' : ''}`}
              >
                <span>{category.name}</span>
                <span className="num tabular-nums text-xs text-[var(--text-muted)]">
                  {count}
                </span>
              </button>
            );
          })}
        </nav>

        {/* Two-pane body: sticky index rail + the single scrolling step list. */}
        <div className="flex gap-3 min-h-0 flex-1">
          {/* Category index rail — all 11 categories, live counts, scroll-spy. */}
          <nav
            aria-label="Jump to step category"
            data-testid="library-category-rail"
            className={`${compact ? 'hidden' : 'hidden md:flex'} flex-col gap-0.5 w-36 shrink-0 sticky top-0 self-start max-h-[var(--step-library-list-max-h,60vh)] overflow-y-auto pr-2 border-r border-[var(--border-secondary)]`}
          >
            {STEP_CATEGORIES.map((category) => {
              const count = visibleByCategory.get(category.name)?.length ?? 0;
              const active = activeCategory === category.name;
              return (
                <button
                  key={category.name}
                  type="button"
                  onClick={() => scrollToCategory(category.name)}
                  disabled={count === 0}
                  aria-current={active ? 'true' : undefined}
                  className={`flex items-center justify-between gap-2 px-2 py-1.5 rounded-md text-left text-xs transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)] ${
                    active
                      ? 'bg-[color-mix(in_srgb,var(--primary)_14%,transparent)] text-[var(--text-primary)] font-medium'
                      : 'text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]'
                  } ${count === 0 ? 'opacity-40' : ''}`}
                >
                  <span className="truncate">{category.name}</span>
                  <span className="num tabular-nums text-xs text-[var(--text-muted)]">
                    {count}
                  </span>
                </button>
              );
            })}
          </nav>

          {/* The ONE scroll container — always renders every non-empty category as
              a sticky-headed section so the list is scannable, never modal. */}
          <div
            ref={scrollerRef}
            data-testid="library-step-list"
            className="flex-1 min-w-0 max-h-[var(--step-library-list-max-h,60vh)] overflow-y-auto space-y-3"
          >
            {STEP_CATEGORIES.map((category) => {
              const categorySteps = visibleByCategory.get(category.name) ?? [];
              if (categorySteps.length === 0) return null;

              const isSubgrouped = SUBGROUPED_CATEGORIES.has(category.name);
              const subGroups = isSubgrouped
                ? groupStepsBySubgroup(categorySteps)
                : ([[category.name, categorySteps]] as Array<[string, StepDefinition[]]>);

              return (
                <section
                  key={category.name}
                  ref={(el) => registerSection(category.name, el)}
                  data-cat={category.name}
                  className="border border-[var(--border-secondary)] rounded-lg overflow-hidden"
                >
                  {/* Category header — pins while you scroll its rows. */}
                  <div className="sticky top-0 z-[1] flex items-center gap-2 px-3 py-2 bg-[var(--bg-secondary)] border-b border-[var(--border-secondary)]">
                    <span className="text-sm font-semibold text-[var(--text-primary)]">
                      {category.name}
                    </span>
                    <Badge variant="outline" size="sm">
                      {categorySteps.length}
                    </Badge>
                    <span className="text-xs text-[var(--text-muted)] ml-auto truncate">
                      {category.description}
                    </span>
                  </div>
                  {/* Category steps (optionally sub-grouped). */}
                  <div className="p-2 space-y-2">
                    {subGroups.map(([subgroup, subSteps]) => (
                      <div key={subgroup}>
                        {isSubgrouped && (
                          <h4 className="flex items-center gap-2 px-1 pt-1 pb-1.5 text-xs font-semibold uppercase tracking-wide text-[var(--text-muted)]">
                            <span>{subgroup}</span>
                            <span className="num tabular-nums text-[var(--text-muted)]">
                              {subSteps.length}
                            </span>
                            <span
                              className="flex-1 h-px bg-[var(--border-secondary)]"
                              aria-hidden="true"
                            />
                          </h4>
                        )}
                        <StepGrid steps={subSteps} onInsert={handleInsert} onDocs={onDocs} />
                      </div>
                    ))}
                  </div>
                </section>
              );
            })}
            {filteredCount === 0 && (
              <div className="text-center py-8 text-[var(--text-muted)]">
                <Search className="w-8 h-8 mx-auto mb-2 opacity-50" />
                <p className="text-sm">No steps found matching "{stepSearch}"</p>
              </div>
            )}
          </div>
        </div>
      </CardContent>

      {/* Quick Docs Modal — self-contained so the per-step docs button works
          without any wiring from the shell. */}
      {quickDocs && (
        <QuickDocsModal
          type={quickDocs.type}
          itemType={quickDocs.itemType}
          isOpen={true}
          onClose={() => setQuickDocs(null)}
        />
      )}
    </Card>
  );
}
