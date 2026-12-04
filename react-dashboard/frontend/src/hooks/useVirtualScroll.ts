/**
 * Virtual Scroll Hook
 * Provides virtual scrolling logic for efficient rendering of large lists
 */

import { useState, useCallback, useRef, useMemo } from 'react';

export interface VirtualScrollOptions {
  /** Total number of items in the list */
  itemCount: number;
  /** Height of each item in pixels */
  itemHeight: number;
  /** Height of the viewport container in pixels */
  containerHeight: number;
  /** Number of extra items to render above and below viewport (overscan) */
  overscan?: number;
  /** Scroll position (for controlled scrolling) */
  scrollTop?: number;
  /** Callback when scroll position changes */
  onScroll?: (scrollTop: number) => void;
}

export interface VirtualScrollResult {
  /** Index of first visible item */
  startIndex: number;
  /** Index of last visible item */
  endIndex: number;
  /** Items to render (including overscan) */
  visibleItems: number[];
  /** Total height of all items */
  totalHeight: number;
  /** Offset from top for the first visible item */
  offsetTop: number;
  /** Current scroll position */
  scrollTop: number;
  /** Scroll to a specific item index */
  scrollToIndex: (index: number, align?: 'start' | 'center' | 'end') => void;
  /** Handle scroll event */
  onScrollHandler: (event: React.UIEvent<HTMLElement>) => void;
  /** Ref to attach to scrollable container */
  containerRef: React.RefObject<HTMLDivElement | null>;
}

/**
 * Custom hook for virtual scrolling
 * Calculates visible range and provides scroll utilities
 */
export function useVirtualScroll({
  itemCount,
  itemHeight,
  containerHeight,
  overscan = 5,
  scrollTop: controlledScrollTop,
  onScroll,
}: VirtualScrollOptions): VirtualScrollResult {
  const [internalScrollTop, setInternalScrollTop] = useState(0);
  const containerRef = useRef<HTMLDivElement>(null);

  // Use controlled or internal scroll position
  const scrollTop = controlledScrollTop ?? internalScrollTop;

  // Calculate total height
  const totalHeight = useMemo(() => itemCount * itemHeight, [itemCount, itemHeight]);

  // Calculate visible range
  const { startIndex, endIndex, offsetTop } = useMemo(() => {
    const start = Math.max(0, Math.floor(scrollTop / itemHeight) - overscan);
    const visibleCount = Math.ceil(containerHeight / itemHeight);
    const end = Math.min(itemCount - 1, start + visibleCount + overscan * 2);

    return {
      startIndex: start,
      endIndex: end,
      offsetTop: start * itemHeight,
    };
  }, [scrollTop, itemHeight, containerHeight, itemCount, overscan]);

  // Generate array of visible item indices
  const visibleItems = useMemo(() => {
    const items: number[] = [];
    for (let i = startIndex; i <= endIndex; i++) {
      items.push(i);
    }
    return items;
  }, [startIndex, endIndex]);

  // Handle scroll events
  const onScrollHandler = useCallback(
    (event: React.UIEvent<HTMLElement>) => {
      const newScrollTop = event.currentTarget.scrollTop;
      setInternalScrollTop(newScrollTop);
      onScroll?.(newScrollTop);
    },
    [onScroll]
  );

  // Scroll to a specific index
  const scrollToIndex = useCallback(
    (index: number, align: 'start' | 'center' | 'end' = 'start') => {
      if (!containerRef.current) return;

      const clampedIndex = Math.max(0, Math.min(index, itemCount - 1));
      let targetScrollTop = clampedIndex * itemHeight;

      // Adjust for alignment
      if (align === 'center') {
        targetScrollTop -= (containerHeight - itemHeight) / 2;
      } else if (align === 'end') {
        targetScrollTop -= containerHeight - itemHeight;
      }

      // Clamp scroll position
      const maxScrollTop = totalHeight - containerHeight;
      targetScrollTop = Math.max(0, Math.min(targetScrollTop, maxScrollTop));

      containerRef.current.scrollTop = targetScrollTop;
      setInternalScrollTop(targetScrollTop);
      onScroll?.(targetScrollTop);
    },
    [itemCount, itemHeight, containerHeight, totalHeight, onScroll]
  );

  return {
    startIndex,
    endIndex,
    visibleItems,
    totalHeight,
    offsetTop,
    scrollTop,
    scrollToIndex,
    onScrollHandler,
    containerRef,
  };
}

export interface VariableHeightScrollOptions {
  /** Total number of items */
  itemCount: number;
  /** Function to get height of item at index */
  getItemHeight: (index: number) => number;
  /** Height of the viewport container */
  containerHeight: number;
  /** Number of extra items to render above and below viewport */
  overscan?: number;
  /** Estimated item height for items not yet measured */
  estimatedItemHeight?: number;
}

export interface VariableHeightScrollResult {
  /** Index of first visible item */
  startIndex: number;
  /** Index of last visible item */
  endIndex: number;
  /** Items to render (including overscan) */
  visibleItems: number[];
  /** Total height of all items */
  totalHeight: number;
  /** Offset from top for the first visible item */
  offsetTop: number;
  /** Get offset for a specific item */
  getItemOffset: (index: number) => number;
  /** Handle scroll event */
  onScrollHandler: (event: React.UIEvent<HTMLElement>) => void;
  /** Scroll to a specific item index */
  scrollToIndex: (index: number, align?: 'start' | 'center' | 'end') => void;
  /** Ref to attach to scrollable container */
  containerRef: React.RefObject<HTMLDivElement | null>;
}

/**
 * Custom hook for virtual scrolling with variable item heights
 */
export function useVariableHeightScroll({
  itemCount,
  getItemHeight,
  containerHeight,
  overscan = 3,
  estimatedItemHeight = 40,
}: VariableHeightScrollOptions): VariableHeightScrollResult {
  const [scrollTop, setScrollTop] = useState(0);
  const containerRef = useRef<HTMLDivElement>(null);

  // Calculate item offsets (memoized)
  const itemOffsets = useMemo(() => {
    const offsets: number[] = [0];
    for (let i = 0; i < itemCount; i++) {
      const height = getItemHeight(i);
      offsets.push(offsets[i] + height);
    }
    return offsets;
  }, [itemCount, getItemHeight]);

  const totalHeight = itemOffsets[itemCount] || 0;

  // Binary search to find start index
  const findStartIndex = useCallback(
    (scrollTop: number) => {
      let low = 0;
      let high = itemCount - 1;

      while (low <= high) {
        const mid = Math.floor((low + high) / 2);
        const offset = itemOffsets[mid];

        if (offset === scrollTop) {
          return mid;
        } else if (offset < scrollTop) {
          low = mid + 1;
        } else {
          high = mid - 1;
        }
      }

      return Math.max(0, low - 1);
    },
    [itemOffsets, itemCount]
  );

  // Calculate visible range
  const { startIndex, endIndex, offsetTop } = useMemo(() => {
    const start = Math.max(0, findStartIndex(scrollTop) - overscan);
    let end = start;
    let currentOffset = itemOffsets[start];
    const viewportEnd = scrollTop + containerHeight;

    // Find end index
    while (end < itemCount && currentOffset < viewportEnd + estimatedItemHeight * overscan) {
      currentOffset = itemOffsets[end + 1];
      end++;
    }

    end = Math.min(itemCount - 1, end + overscan);

    return {
      startIndex: start,
      endIndex: end,
      offsetTop: itemOffsets[start],
    };
  }, [scrollTop, containerHeight, itemCount, findStartIndex, itemOffsets, overscan, estimatedItemHeight]);

  // Generate array of visible item indices
  const visibleItems = useMemo(() => {
    const items: number[] = [];
    for (let i = startIndex; i <= endIndex; i++) {
      items.push(i);
    }
    return items;
  }, [startIndex, endIndex]);

  // Handle scroll events
  const onScrollHandler = useCallback((event: React.UIEvent<HTMLElement>) => {
    setScrollTop(event.currentTarget.scrollTop);
  }, []);

  // Get offset for a specific item
  const getItemOffset = useCallback(
    (index: number) => {
      return itemOffsets[Math.max(0, Math.min(index, itemCount))] || 0;
    },
    [itemOffsets, itemCount]
  );

  // Scroll to a specific index
  const scrollToIndex = useCallback(
    (index: number, align: 'start' | 'center' | 'end' = 'start') => {
      if (!containerRef.current) return;

      const clampedIndex = Math.max(0, Math.min(index, itemCount - 1));
      let targetScrollTop = itemOffsets[clampedIndex];

      // Adjust for alignment
      const itemHeight = getItemHeight(clampedIndex);
      if (align === 'center') {
        targetScrollTop -= (containerHeight - itemHeight) / 2;
      } else if (align === 'end') {
        targetScrollTop -= containerHeight - itemHeight;
      }

      // Clamp scroll position
      const maxScrollTop = totalHeight - containerHeight;
      targetScrollTop = Math.max(0, Math.min(targetScrollTop, maxScrollTop));

      containerRef.current.scrollTop = targetScrollTop;
      setScrollTop(targetScrollTop);
    },
    [itemCount, itemOffsets, getItemHeight, containerHeight, totalHeight]
  );

  return {
    startIndex,
    endIndex,
    visibleItems,
    totalHeight,
    offsetTop,
    getItemOffset,
    onScrollHandler,
    scrollToIndex,
    containerRef,
  };
}
