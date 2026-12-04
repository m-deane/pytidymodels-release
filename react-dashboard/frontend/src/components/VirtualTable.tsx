/**
 * VirtualTable Component
 * High-performance virtualized table for large datasets (1000+ rows)
 * Features: virtual scrolling, column sorting, column resizing, sticky header
 */

import { useState, useMemo, useRef, useCallback, useEffect } from 'react';
import { clsx } from 'clsx';
import { ChevronUp, ChevronDown, ChevronsUpDown, GripVertical } from 'lucide-react';
import { useVirtualScroll } from '../hooks/useVirtualScroll';
import { SkeletonTable } from './common/LoadingSkeleton';

/** Pixels a column resizes per arrow-key press (keyboard-resizable columns). */
const KEYBOARD_RESIZE_STEP = 16;

export interface VirtualTableColumn<T> {
  /** Unique key for the column */
  key: keyof T | string;
  /** Column header content */
  header: React.ReactNode;
  /** Whether the column is sortable */
  sortable?: boolean;
  /** Initial width of the column in pixels */
  width?: number;
  /** Minimum width when resizing */
  minWidth?: number;
  /** Maximum width when resizing */
  maxWidth?: number;
  /** Whether the column is resizable */
  resizable?: boolean;
  /** Text alignment */
  align?: 'left' | 'center' | 'right';
  /** Custom render function for cell content */
  render?: (value: unknown, row: T, index: number) => React.ReactNode;
  /** Additional className for cells */
  className?: string;
}

export interface VirtualTableProps<T> {
  /** Array of data rows */
  data: T[];
  /** Column definitions */
  columns: VirtualTableColumn<T>[];
  /** Function to extract unique key from each row */
  keyField: keyof T | ((row: T, index: number) => string);
  /** Height of each row in pixels */
  rowHeight?: number;
  /** Height of the header in pixels */
  headerHeight?: number;
  /** Total height of the table container */
  height?: number;
  /** Maximum height of the table container */
  maxHeight?: string;
  /** Whether to enable column sorting */
  sortable?: boolean;
  /** Whether to enable column resizing */
  resizable?: boolean;
  /** Whether to stripe rows */
  striped?: boolean;
  /** Whether rows are hoverable */
  hoverable?: boolean;
  /** Callback when row is clicked */
  onRowClick?: (row: T, index: number) => void;
  /** Currently selected row */
  selectedRow?: T | null;
  /** Message to display when no data */
  emptyMessage?: string;
  /** Whether data is loading */
  loading?: boolean;
  /** Additional className for the container */
  className?: string;
  /** Show scroll position indicator */
  showScrollIndicator?: boolean;
  /** Show row count */
  showRowCount?: boolean;
  /** Unique ID for persisting column widths to localStorage */
  tableId?: string;
}

type SortDirection = 'asc' | 'desc' | null;

interface ColumnWidths {
  [key: string]: number;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function VirtualTable<T extends Record<string, any>>({
  data,
  columns,
  keyField,
  rowHeight = 40,
  headerHeight = 44,
  height = 600,
  maxHeight,
  sortable = true,
  resizable = true,
  striped = true,
  hoverable = true,
  onRowClick,
  selectedRow,
  emptyMessage = 'No data available',
  loading = false,
  className,
  showScrollIndicator = true,
  showRowCount = true,
  tableId,
}: VirtualTableProps<T>) {
  const [sortKey, setSortKey] = useState<string | null>(null);
  const [sortDirection, setSortDirection] = useState<SortDirection>(null);
  const [columnWidths, setColumnWidths] = useState<ColumnWidths>(() => {
    // Try to restore saved widths from localStorage
    if (tableId) {
      try {
        const stored = localStorage.getItem(`table-widths-${tableId}`);
        if (stored) {
          const saved = JSON.parse(stored) as ColumnWidths;
          // Merge: use saved widths where available, fall back to column defaults
          const merged: ColumnWidths = {};
          columns.forEach((col) => {
            const key = String(col.key);
            merged[key] = saved[key] ?? col.width ?? 150;
          });
          return merged;
        }
      } catch {
        // Corrupt data, fall through to defaults
      }
    }
    const widths: ColumnWidths = {};
    columns.forEach((col) => {
      if (col.width) {
        widths[String(col.key)] = col.width;
      }
    });
    return widths;
  });
  const [resizingColumn, setResizingColumn] = useState<string | null>(null);
  const resizeStartX = useRef<number>(0);
  const resizeStartWidth = useRef<number>(0);

  // Persist column widths to localStorage on change
  useEffect(() => {
    if (tableId && Object.keys(columnWidths).length > 0) {
      try {
        localStorage.setItem(`table-widths-${tableId}`, JSON.stringify(columnWidths));
      } catch {
        // localStorage full or unavailable - ignore silently
      }
    }
  }, [tableId, columnWidths]);

  // Sort data
  const sortedData = useMemo(() => {
    if (!sortKey || !sortDirection) return data;

    return [...data].sort((a, b) => {
      const aVal = a[sortKey];
      const bVal = b[sortKey];

      if (aVal === null || aVal === undefined) return 1;
      if (bVal === null || bVal === undefined) return -1;

      let comparison = 0;
      if (typeof aVal === 'number' && typeof bVal === 'number') {
        comparison = aVal - bVal;
      } else if (aVal instanceof Date && bVal instanceof Date) {
        comparison = aVal.getTime() - bVal.getTime();
      } else {
        comparison = String(aVal).localeCompare(String(bVal));
      }

      return sortDirection === 'asc' ? comparison : -comparison;
    });
  }, [data, sortKey, sortDirection]);

  // Handle sorting
  const handleSort = useCallback(
    (key: string) => {
      if (!sortable) return;

      if (sortKey === key) {
        if (sortDirection === 'asc') {
          setSortDirection('desc');
        } else if (sortDirection === 'desc') {
          setSortKey(null);
          setSortDirection(null);
        }
      } else {
        setSortKey(key);
        setSortDirection('asc');
      }
    },
    [sortable, sortKey, sortDirection]
  );

  // Get sort icon
  const getSortIcon = useCallback(
    (key: string, columnSortable?: boolean) => {
      if (!sortable || columnSortable === false) return null;

      if (sortKey !== key) {
        return <ChevronsUpDown className="w-4 h-4 text-[var(--text-muted)]" />;
      }

      return sortDirection === 'asc' ? (
        <ChevronUp className="w-4 h-4 text-[var(--accent-text)]" />
      ) : (
        <ChevronDown className="w-4 h-4 text-[var(--accent-text)]" />
      );
    },
    [sortable, sortKey, sortDirection]
  );

  // Handle column resize
  const handleResizeStart = useCallback(
    (e: React.MouseEvent, columnKey: string) => {
      if (!resizable) return;

      e.preventDefault();
      e.stopPropagation();

      const column = columns.find((col) => String(col.key) === columnKey);
      if (!column || column.resizable === false) return;

      setResizingColumn(columnKey);
      resizeStartX.current = e.clientX;
      resizeStartWidth.current = columnWidths[columnKey] || column.width || 150;
    },
    [resizable, columns, columnWidths]
  );

  // Handle resize move
  useEffect(() => {
    if (!resizingColumn) return;

    const handleMouseMove = (e: MouseEvent) => {
      const column = columns.find((col) => String(col.key) === resizingColumn);
      if (!column) return;

      const delta = e.clientX - resizeStartX.current;
      let newWidth = resizeStartWidth.current + delta;

      // Apply min/max constraints
      if (column.minWidth) newWidth = Math.max(newWidth, column.minWidth);
      if (column.maxWidth) newWidth = Math.min(newWidth, column.maxWidth);

      setColumnWidths((prev) => ({
        ...prev,
        [resizingColumn]: newWidth,
      }));
    };

    const handleMouseUp = () => {
      setResizingColumn(null);
    };

    document.addEventListener('mousemove', handleMouseMove);
    document.addEventListener('mouseup', handleMouseUp);

    return () => {
      document.removeEventListener('mousemove', handleMouseMove);
      document.removeEventListener('mouseup', handleMouseUp);
    };
  }, [resizingColumn, columns]);

  // Keyboard column resize: Left/Right arrows on a focused resize handle adjust
  // the column width by KEYBOARD_RESIZE_STEP (roadmap Phase 4 #13, doc 04 §2.6).
  const handleResizeKeyDown = useCallback(
    (e: React.KeyboardEvent, columnKey: string) => {
      if (!resizable) return;
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      const column = columns.find((col) => String(col.key) === columnKey);
      if (!column || column.resizable === false) return;

      e.preventDefault();
      const current = columnWidths[columnKey] || column.width || 150;
      const delta = e.key === 'ArrowRight' ? KEYBOARD_RESIZE_STEP : -KEYBOARD_RESIZE_STEP;
      let next = current + delta;
      if (column.minWidth) next = Math.max(next, column.minWidth);
      else next = Math.max(next, 48);
      if (column.maxWidth) next = Math.min(next, column.maxWidth);

      setColumnWidths((prev) => ({ ...prev, [columnKey]: next }));
    },
    [resizable, columns, columnWidths]
  );

  // Virtual scrolling
  const containerHeight = height - headerHeight - (showRowCount ? 32 : 0);
  const {
    visibleItems,
    totalHeight,
    offsetTop,
    scrollTop,
    onScrollHandler,
    containerRef,
  } = useVirtualScroll({
    itemCount: sortedData.length,
    itemHeight: rowHeight,
    containerHeight,
    overscan: 5,
  });

  // Format cell value
  const getValue = useCallback((row: T, key: string): unknown => {
    if (key.includes('.')) {
      const keys = key.split('.');
      let value: unknown = row;
      for (const k of keys) {
        value = (value as Record<string, unknown>)?.[k];
      }
      return value;
    }
    return row[key];
  }, []);

  const formatValue = useCallback((value: unknown): string => {
    if (value === null || value === undefined) return '-';
    if (typeof value === 'number') {
      return Number.isInteger(value) ? value.toString() : value.toFixed(4);
    }
    if (value instanceof Date) {
      return value.toISOString();
    }
    return String(value);
  }, []);

  // Get row key
  const getRowKey = useCallback(
    (row: T, index: number): string => {
      return typeof keyField === 'function' ? keyField(row, index) : String(row[keyField]);
    },
    [keyField]
  );

  // Check if row is selected
  const isRowSelected = useCallback(
    (row: T, index: number): boolean => {
      if (!selectedRow) return false;
      const rowKey = getRowKey(row, index);
      const selectedKey = getRowKey(selectedRow, -1);
      return rowKey === selectedKey;
    },
    [selectedRow, getRowKey]
  );

  // Scroll percentage
  const scrollPercentage = useMemo(() => {
    if (totalHeight <= containerHeight) return 100;
    const maxScroll = totalHeight - containerHeight;
    return Math.round((scrollTop / maxScroll) * 100);
  }, [scrollTop, totalHeight, containerHeight]);

  return (
    <div
      role="grid"
      aria-rowcount={sortedData.length}
      aria-colcount={columns.length}
      aria-busy={loading || undefined}
      className={clsx(
        'flex flex-col rounded-lg border border-[var(--border-primary)] bg-[var(--bg-secondary)] overflow-hidden',
        className
      )}
      style={{ height: maxHeight ? undefined : height, maxHeight }}
    >
      {/* Header */}
      <div
        role="rowgroup"
        className="bg-[var(--bg-tertiary)] border-b border-[var(--border-primary)] overflow-hidden"
        style={{ height: headerHeight }}
      >
        <div role="row" className="flex" style={{ userSelect: resizingColumn ? 'none' : 'auto' }}>
          {columns.map((column, colIndex) => {
            const columnKey = String(column.key);
            const width = columnWidths[columnKey] || column.width || 150;
            const isSortable = sortable && column.sortable !== false;
            const ariaSort: React.AriaAttributes['aria-sort'] = isSortable
              ? sortKey === columnKey
                ? sortDirection === 'asc'
                  ? 'ascending'
                  : sortDirection === 'desc'
                    ? 'descending'
                    : 'none'
                : 'none'
              : undefined;

            return (
              <div
                key={columnKey}
                role="columnheader"
                aria-colindex={colIndex + 1}
                aria-sort={ariaSort}
                tabIndex={isSortable ? 0 : undefined}
                className={clsx(
                  'relative flex items-center font-semibold text-sm text-[var(--text-secondary)] border-r border-[var(--border-primary)] last:border-r-0',
                  isSortable && 'cursor-pointer select-none hover:text-[var(--text-primary)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] focus-visible:ring-inset',
                  column.className
                )}
                style={{
                  width,
                  minWidth: width,
                  maxWidth: width,
                  height: headerHeight,
                  padding: '0 12px',
                }}
                onClick={() => isSortable && handleSort(columnKey)}
                onKeyDown={
                  isSortable
                    ? (e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          handleSort(columnKey);
                        }
                      }
                    : undefined
                }
              >
                <div
                  className={clsx(
                    'flex items-center gap-1 flex-1',
                    column.align === 'center' && 'justify-center',
                    column.align === 'right' && 'justify-end'
                  )}
                >
                  {column.header}
                  {getSortIcon(columnKey, column.sortable)}
                </div>

                {/* Resize handle — mouse drag or Left/Right arrow when focused. */}
                {resizable && column.resizable !== false && (
                  <div
                    role="separator"
                    aria-orientation="vertical"
                    aria-label={`Resize column ${typeof column.header === 'string' ? column.header : columnKey}`}
                    tabIndex={0}
                    className={clsx(
                      'absolute right-0 top-0 h-full w-1 cursor-col-resize hover:bg-[var(--primary)] transition-colors focus:outline-none focus-visible:bg-[var(--primary)] focus-visible:w-1.5',
                      resizingColumn === columnKey && 'bg-[var(--primary)]'
                    )}
                    onMouseDown={(e) => handleResizeStart(e, columnKey)}
                    onClick={(e) => e.stopPropagation()}
                    onKeyDown={(e) => handleResizeKeyDown(e, columnKey)}
                  >
                    <GripVertical className="w-3 h-3 absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 text-[var(--text-muted)] pointer-events-none" />
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Body */}
      <div
        ref={containerRef}
        className="flex-1 overflow-auto relative"
        style={{ height: containerHeight }}
        onScroll={onScrollHandler}
      >
        {loading ? (
          <div className="p-4">
            <SkeletonTable rows={Math.max(3, Math.floor(containerHeight / rowHeight) - 1)} />
          </div>
        ) : sortedData.length === 0 ? (
          <div role="row" className="flex items-center justify-center h-full text-[var(--text-muted)]">
            <span role="gridcell">{emptyMessage}</span>
          </div>
        ) : (
          <div role="rowgroup" style={{ height: totalHeight, position: 'relative' }}>
            <div style={{ transform: `translateY(${offsetTop}px)` }}>
              {visibleItems.map((index) => {
                const row = sortedData[index];
                const rowKey = getRowKey(row, index);
                const isSelected = isRowSelected(row, index);

                return (
                  <div
                    key={rowKey}
                    role="row"
                    aria-rowindex={index + 1}
                    aria-selected={isSelected || undefined}
                    className={clsx(
                      'flex border-b border-[var(--border-primary)]',
                      striped && index % 2 === 1 && 'bg-[var(--bg-tertiary)]/50',
                      hoverable && 'hover:bg-[var(--bg-hover)] transition-colors',
                      onRowClick && 'cursor-pointer',
                      isSelected && 'bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] hover:bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)]'
                    )}
                    style={{ height: rowHeight }}
                    onClick={() => onRowClick?.(row, index)}
                  >
                    {columns.map((column, colIndex) => {
                      const columnKey = String(column.key);
                      const width = columnWidths[columnKey] || column.width || 150;
                      const value = getValue(row, columnKey);

                      return (
                        <div
                          key={columnKey}
                          role="gridcell"
                          aria-colindex={colIndex + 1}
                          className={clsx(
                            'flex items-center text-sm text-[var(--text-primary)] border-r border-[var(--border-primary)] last:border-r-0',
                            column.align === 'center' && 'justify-center',
                            column.align === 'right' && 'justify-end',
                            column.className
                          )}
                          style={{
                            width,
                            minWidth: width,
                            maxWidth: width,
                            padding: '0 12px',
                          }}
                        >
                          {column.render ? column.render(value, row, index) : formatValue(value)}
                        </div>
                      );
                    })}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Footer with row count and scroll indicator */}
      {showRowCount && (
        <div className="flex items-center justify-between px-4 py-2 bg-[var(--bg-tertiary)] border-t border-[var(--border-primary)] text-xs text-[var(--text-muted)]">
          <div>
            {sortedData.length.toLocaleString()} {sortedData.length === 1 ? 'row' : 'rows'}
            {sortKey && sortDirection && (
              <span className="ml-2">
                (sorted by {sortKey} {sortDirection === 'asc' ? '↑' : '↓'})
              </span>
            )}
          </div>
          {showScrollIndicator && sortedData.length > 0 && (
            <div className="flex items-center gap-2">
              <span>Scroll: {scrollPercentage}%</span>
              <div className="w-24 h-1.5 bg-[var(--bg-primary)] rounded-full overflow-hidden">
                <div
                  className="h-full bg-[var(--primary)] transition-[width]"
                  style={{ width: `${scrollPercentage}%` }}
                />
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
