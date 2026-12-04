/**
 * VirtualList Component
 * Virtualized list for simple item rendering with infinite scroll support
 */

import { useCallback, useRef, useEffect } from 'react';
import { clsx } from 'clsx';
import { useVirtualScroll } from '../hooks/useVirtualScroll';
import { Skeleton } from './common/LoadingSkeleton';

export interface VirtualListProps<T> {
  /** Array of items to render */
  items: T[];
  /** Height of each item in pixels */
  itemHeight: number;
  /** Height of the list container */
  height?: number;
  /** Maximum height of the list container */
  maxHeight?: string;
  /** Function to render each item */
  renderItem: (item: T, index: number) => React.ReactNode;
  /** Function to extract unique key from each item */
  keyExtractor: (item: T, index: number) => string;
  /** Additional className for the container */
  className?: string;
  /** Message to display when no items */
  emptyMessage?: string;
  /** Whether data is loading */
  loading?: boolean;
  /** Callback when item is clicked */
  onItemClick?: (item: T, index: number) => void;
  /** Whether items are hoverable */
  hoverable?: boolean;
  /** Number of extra items to render above and below viewport */
  overscan?: number;
  /** Enable infinite scroll */
  infiniteScroll?: boolean;
  /** Callback when scrolled near the end (for infinite scroll) */
  onLoadMore?: () => void;
  /** Distance from bottom to trigger onLoadMore (in pixels) */
  loadMoreThreshold?: number;
  /** Whether more items are being loaded */
  isLoadingMore?: boolean;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function VirtualList<T = any>({
  items,
  itemHeight,
  height = 600,
  maxHeight,
  renderItem,
  keyExtractor,
  className,
  emptyMessage = 'No items',
  loading = false,
  onItemClick,
  hoverable = false,
  overscan = 5,
  infiniteScroll = false,
  onLoadMore,
  loadMoreThreshold = 200,
  isLoadingMore = false,
}: VirtualListProps<T>) {
  const lastScrollTop = useRef(0);
  const loadMoreTriggered = useRef(false);

  // Virtual scrolling
  const {
    visibleItems,
    totalHeight,
    offsetTop,
    onScrollHandler,
    containerRef,
  } = useVirtualScroll({
    itemCount: items.length,
    itemHeight,
    containerHeight: height,
    overscan,
  });

  // Handle infinite scroll
  const handleScroll = useCallback(
    (event: React.UIEvent<HTMLElement>) => {
      onScrollHandler(event);

      if (!infiniteScroll || !onLoadMore) return;

      const target = event.currentTarget;
      const scrollTop = target.scrollTop;
      const scrollHeight = target.scrollHeight;
      const clientHeight = target.clientHeight;

      // Check if scrolling down
      const isScrollingDown = scrollTop > lastScrollTop.current;
      lastScrollTop.current = scrollTop;

      if (!isScrollingDown) {
        loadMoreTriggered.current = false;
        return;
      }

      // Check if near bottom
      const distanceFromBottom = scrollHeight - scrollTop - clientHeight;
      if (distanceFromBottom < loadMoreThreshold && !loadMoreTriggered.current && !isLoadingMore) {
        loadMoreTriggered.current = true;
        onLoadMore();
      }
    },
    [onScrollHandler, infiniteScroll, onLoadMore, loadMoreThreshold, isLoadingMore]
  );

  // Reset load more trigger when items change
  useEffect(() => {
    loadMoreTriggered.current = false;
  }, [items]);

  // Note: scrollToIndex can be exposed via ref if needed in the future

  return (
    <div
      className={clsx(
        'rounded-lg border border-[var(--border-primary)] bg-[var(--bg-secondary)] overflow-hidden',
        className
      )}
      style={{ height: maxHeight ? undefined : height, maxHeight }}
    >
      <div
        ref={containerRef}
        className="h-full overflow-auto relative"
        onScroll={handleScroll}
      >
        {loading ? (
          <div
            className="space-y-2 p-3"
            role="status"
            aria-busy="true"
            aria-label="Loading list"
          >
            {Array.from({ length: Math.max(3, Math.floor(height / itemHeight) - 1) }).map((_, i) => (
              <Skeleton key={i} style={{ height: itemHeight - 8 }} className="w-full" />
            ))}
          </div>
        ) : items.length === 0 ? (
          <div className="flex items-center justify-center h-full text-[var(--text-muted)]">
            {emptyMessage}
          </div>
        ) : (
          <div style={{ height: totalHeight, position: 'relative' }}>
            <div style={{ transform: `translateY(${offsetTop}px)` }}>
              {visibleItems.map((index) => {
                const item = items[index];
                const key = keyExtractor(item, index);

                return (
                  <div
                    key={key}
                    className={clsx(
                      'border-b border-[var(--border-primary)] last:border-b-0',
                      hoverable && 'hover:bg-[var(--bg-hover)] transition-colors',
                      onItemClick && 'cursor-pointer'
                    )}
                    style={{ height: itemHeight }}
                    onClick={() => onItemClick?.(item, index)}
                  >
                    {renderItem(item, index)}
                  </div>
                );
              })}
            </div>

            {/* Loading more indicator */}
            {infiniteScroll && isLoadingMore && (
              <div
                className="flex items-center justify-center border-t border-[var(--border-primary)] bg-[var(--bg-tertiary)]"
                style={{ height: itemHeight }}
              >
                <div className="flex items-center gap-2 text-[var(--text-muted)] text-sm">
                  <div className="w-4 h-4 border-2 border-[var(--accent-text)] border-t-transparent rounded-full animate-spin" />
                  Loading more...
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

// Simple list item component for common use cases
export interface SimpleListItemProps {
  /** Main content */
  children: React.ReactNode;
  /** Left icon or avatar */
  leftIcon?: React.ReactNode;
  /** Right content (e.g., actions) */
  rightContent?: React.ReactNode;
  /** Additional className */
  className?: string;
}

export function SimpleListItem({
  children,
  leftIcon,
  rightContent,
  className,
}: SimpleListItemProps) {
  return (
    <div
      className={clsx(
        'flex items-center gap-3 px-4 py-3 h-full',
        className
      )}
    >
      {leftIcon && (
        <div className="flex-shrink-0 text-[var(--text-muted)]">
          {leftIcon}
        </div>
      )}
      <div className="flex-1 min-w-0 text-[var(--text-primary)]">
        {children}
      </div>
      {rightContent && (
        <div className="flex-shrink-0">
          {rightContent}
        </div>
      )}
    </div>
  );
}

// Variable height virtual list
export interface VariableHeightListProps<T> {
  /** Array of items to render */
  items: T[];
  /** Function to get height of item at index */
  getItemHeight: (index: number) => number;
  /** Height of the list container */
  height?: number;
  /** Maximum height of the list container */
  maxHeight?: string;
  /** Function to render each item */
  renderItem: (item: T, index: number) => React.ReactNode;
  /** Function to extract unique key from each item */
  keyExtractor: (item: T, index: number) => string;
  /** Additional className for the container */
  className?: string;
  /** Message to display when no items */
  emptyMessage?: string;
  /** Whether data is loading */
  loading?: boolean;
  /** Callback when item is clicked */
  onItemClick?: (item: T, index: number) => void;
  /** Whether items are hoverable */
  hoverable?: boolean;
  /** Number of extra items to render above and below viewport */
  overscan?: number;
  /**
   * Safety cap on how many items are rendered at once (roadmap Phase 4 #12).
   * VariableHeightList renders items unvirtualized, so an unbounded `items`
   * array can mount thousands of DOM nodes and jank the page. When the input
   * exceeds this cap, only the first `maxRenderedItems` render and a one-line
   * notice tells the user the list was truncated. Pass a larger value (or
   * pre-slice + paginate the data) for known-large callers. Default 300.
   */
  maxRenderedItems?: number;
}

// Renders variable-height items without per-item scroll virtualization, but caps
// the rendered count so a large `items` array cannot mount unbounded DOM nodes.
// For genuinely large datasets prefer the fixed-height `VirtualList`/`VirtualTable`.
export function VariableHeightList<T>({
  items,
  getItemHeight,
  height = 600,
  maxHeight,
  renderItem,
  keyExtractor,
  className,
  emptyMessage = 'No items',
  loading = false,
  onItemClick,
  hoverable = false,
  maxRenderedItems = 300,
}: VariableHeightListProps<T>) {
  const containerRef = useRef<HTMLDivElement>(null);

  const truncated = items.length > maxRenderedItems;
  const renderedItems = truncated ? items.slice(0, maxRenderedItems) : items;

  // Flag large-data callers in development so they switch to a virtualized list.
  useEffect(() => {
    if (truncated && import.meta.env.DEV) {
      console.warn(
        `[VariableHeightList] ${items.length} items exceeds the render cap of ` +
          `${maxRenderedItems}; only the first ${maxRenderedItems} are shown. ` +
          `Use a fixed-height VirtualList/VirtualTable or paginate this caller.`
      );
    }
  }, [truncated, items.length, maxRenderedItems]);

  return (
    <div
      className={clsx(
        'rounded-lg border border-[var(--border-primary)] bg-[var(--bg-secondary)] overflow-hidden',
        className
      )}
      style={{ height: maxHeight ? undefined : height, maxHeight }}
    >
      <div ref={containerRef} className="h-full overflow-auto">
        {loading ? (
          <div
            className="space-y-2 p-3"
            role="status"
            aria-busy="true"
            aria-label="Loading list"
          >
            {Array.from({ length: 6 }).map((_, i) => (
              <Skeleton key={i} className="w-full h-14" />
            ))}
          </div>
        ) : items.length === 0 ? (
          <div className="flex items-center justify-center h-full text-[var(--text-muted)]">
            {emptyMessage}
          </div>
        ) : (
          <div>
            {renderedItems.map((item, index) => {
              const key = keyExtractor(item, index);
              const itemHeight = getItemHeight(index);

              return (
                <div
                  key={key}
                  className={clsx(
                    'border-b border-[var(--border-primary)] last:border-b-0',
                    hoverable && 'hover:bg-[var(--bg-hover)] transition-colors',
                    onItemClick && 'cursor-pointer'
                  )}
                  style={{ minHeight: itemHeight }}
                  onClick={() => onItemClick?.(item, index)}
                >
                  {renderItem(item, index)}
                </div>
              );
            })}
            {truncated && (
              <div className="px-4 py-2 text-center text-xs text-[var(--text-muted)] border-t border-[var(--border-primary)] bg-[var(--bg-tertiary)]">
                Showing {maxRenderedItems.toLocaleString()} of {items.length.toLocaleString()} items.
                Refine your filters to see the rest.
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
