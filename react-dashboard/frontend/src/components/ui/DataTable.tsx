import { clsx } from 'clsx';
import { useState, useMemo, useCallback } from 'react';
import { ChevronUp, ChevronDown, ChevronsUpDown, CheckSquare, Square, Search } from 'lucide-react';

export interface Column<T> {
  key: keyof T | string;
  header: React.ReactNode;
  /**
   * Plain-text name of the column, for a header that is not a string (e.g. a
   * label with a help icon). Used by the portrait card layout and the sort
   * button's accessible name; falls back to the header string, then the key.
   */
  label?: string;
  sortable?: boolean;
  width?: string;
  align?: 'left' | 'center' | 'right';
  render?: (value: unknown, row: T) => React.ReactNode;
  className?: string;
}

export interface DataTableProps<T> {
  columns: Column<T>[];
  data: T[];
  keyField: keyof T | ((row: T, index: number) => string);
  sortable?: boolean;
  striped?: boolean;
  hoverable?: boolean;
  compact?: boolean;
  stickyHeader?: boolean;
  maxHeight?: string;
  emptyMessage?: string;
  loading?: boolean;
  onRowClick?: (row: T) => void;
  selectedRow?: T | null;
  className?: string;
  // Multi-select support
  selectable?: boolean;
  selectedRows?: string[];
  onSelectionChange?: (selectedKeys: string[]) => void;
  // Column filtering
  filterable?: boolean;
}

type SortDirection = 'asc' | 'desc' | null;

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function DataTable<T extends Record<string, any>>({
  columns,
  data,
  keyField,
  sortable = true,
  striped = true,
  hoverable = true,
  compact = false,
  stickyHeader = false,
  maxHeight,
  emptyMessage = 'No data available',
  loading = false,
  onRowClick,
  selectedRow,
  className,
  selectable = false,
  selectedRows = [],
  onSelectionChange,
  filterable = false,
}: DataTableProps<T>) {
  const [sortKey, setSortKey] = useState<string | null>(null);
  const [sortDirection, setSortDirection] = useState<SortDirection>(null);
  const [columnFilters, setColumnFilters] = useState<Record<string, string>>({});

  const handleFilterChange = useCallback((key: string, value: string) => {
    setColumnFilters(prev => {
      if (!value) {
        const next = { ...prev };
        delete next[key];
        return next;
      }
      return { ...prev, [key]: value };
    });
  }, []);

  // Handle checkbox toggle
  const handleToggleRow = (rowKey: string) => {
    if (!onSelectionChange) return;

    const newSelection = selectedRows.includes(rowKey)
      ? selectedRows.filter(k => k !== rowKey)
      : [...selectedRows, rowKey];

    onSelectionChange(newSelection);
  };

  // Handle select all toggle
  const handleToggleAll = () => {
    if (!onSelectionChange) return;

    if (selectedRows.length === sortedData.length) {
      // Deselect all
      onSelectionChange([]);
    } else {
      // Select all
      const allKeys = sortedData.map((row, index) =>
        typeof keyField === 'function' ? keyField(row, index) : String(row[keyField])
      );
      onSelectionChange(allKeys);
    }
  };

  const handleSort = (key: string) => {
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
  };

  // Filter data by column filters
  const filteredData = useMemo(() => {
    const filterKeys = Object.keys(columnFilters);
    if (filterKeys.length === 0) return data;

    return data.filter(row => {
      return filterKeys.every(key => {
        const filterVal = columnFilters[key].toLowerCase();
        const cellVal = row[key];
        if (cellVal === null || cellVal === undefined) return filterVal === '' || filterVal === '-';
        return String(cellVal).toLowerCase().includes(filterVal);
      });
    });
  }, [data, columnFilters]);

  let sortedData = filteredData;
  if (sortKey && sortDirection) {
    sortedData = [...filteredData].sort((a, b) => {
      const aVal = a[sortKey];
      const bVal = b[sortKey];

      if (aVal === null || aVal === undefined) return 1;
      if (bVal === null || bVal === undefined) return -1;

      let comparison = 0;
      if (typeof aVal === 'number' && typeof bVal === 'number') {
        comparison = aVal - bVal;
      } else {
        comparison = String(aVal).localeCompare(String(bVal));
      }

      return sortDirection === 'asc' ? comparison : -comparison;
    });
  }

  const getSortIcon = (key: string, columnSortable?: boolean) => {
    if (!sortable || columnSortable === false) return null;

    if (sortKey !== key) {
      return <ChevronsUpDown className="w-4 h-4 text-[var(--text-muted)]" />;
    }

    return sortDirection === 'asc' ? (
      <ChevronUp className="w-4 h-4 text-[var(--accent-text)]" />
    ) : (
      <ChevronDown className="w-4 h-4 text-[var(--accent-text)]" />
    );
  };

  const getValue = (row: T, key: string): unknown => {
    if (key.includes('.')) {
      const keys = key.split('.');
      let value: unknown = row;
      for (const k of keys) {
        value = (value as Record<string, unknown>)?.[k];
      }
      return value;
    }
    return row[key];
  };

  const formatValue = (value: unknown): string => {
    if (value === null || value === undefined) return '-';
    if (typeof value === 'number') {
      return Number.isInteger(value) ? value.toString() : value.toFixed(4);
    }
    return String(value);
  };

  const wideTable = columns.length > 4;
  const headerLabel = (column: Column<T>): string =>
    column.label ?? (typeof column.header === 'string' ? column.header : String(column.key));

  return (
    <div
      className={clsx(
        // H-P1-58: only a maxHeight table owns a vertical scrollport; otherwise the
        // wrapper scrolls on x alone so the page, not the wrapper, is the scroll owner.
        'data-table rounded-lg border border-[var(--border)] bg-[var(--surface)]',
        maxHeight ? 'overflow-auto' : 'overflow-x-auto [overflow-y:clip]',
        wideTable && 'data-table-cards',
        maxHeight && 'data-table-scroll',
        className
      )}
      style={{ maxHeight }}
    >
      <table className="w-full border-collapse">
        <thead
          className={clsx(
            'bg-[var(--surface-2)]',
            stickyHeader && 'data-table-sticky sticky top-0 z-10'
          )}
        >
          <tr>
            {selectable && (
              <th
                scope="col"
                className={clsx(
                  'text-center font-semibold text-[var(--text-secondary)] border-b border-[var(--border-primary)]',
                  compact ? 'px-3 py-2 text-xs' : 'px-4 py-3 text-sm'
                )}
                style={{ width: '40px' }}
              >
                <button
                  type="button"
                  onClick={handleToggleAll}
                  className="shell-hit flex items-center justify-center w-full hover:text-[var(--accent-text)] transition-colors"
                  title={selectedRows.length === sortedData.length ? 'Deselect all' : 'Select all'}
                  aria-label={selectedRows.length === sortedData.length ? 'Deselect all rows' : 'Select all rows'}
                  aria-pressed={selectedRows.length === sortedData.length && sortedData.length > 0}
                >
                  {selectedRows.length === sortedData.length && sortedData.length > 0 ? (
                    <CheckSquare className="w-4 h-4" />
                  ) : (
                    <Square className="w-4 h-4" />
                  )}
                </button>
              </th>
            )}
            {columns.map((column) => {
              const colKey = String(column.key);
              const isSortable = sortable && column.sortable !== false;
              // aria-sort communicates the active sort state to assistive tech.
              const ariaSort: 'ascending' | 'descending' | 'none' | undefined = isSortable
                ? sortKey === colKey
                  ? sortDirection === 'asc'
                    ? 'ascending'
                    : sortDirection === 'desc'
                      ? 'descending'
                      : 'none'
                  : 'none'
                : undefined;
              const headerInner = (
                <div className={clsx(
                  'flex items-center gap-1',
                  column.align === 'center' && 'justify-center',
                  column.align === 'right' && 'justify-end'
                )}>
                  {column.header}
                  {getSortIcon(colKey, column.sortable)}
                </div>
              );
              return (
                <th
                  key={colKey}
                  scope="col"
                  aria-sort={ariaSort}
                  className={clsx(
                    'text-left font-semibold text-[var(--text-secondary)] border-b border-[var(--border-primary)] whitespace-nowrap',
                    compact ? 'px-3 py-2 text-xs' : 'px-4 py-3 text-sm',
                    column.align === 'center' && 'text-center',
                    column.align === 'right' && 'text-right',
                    column.className
                  )}
                  style={{ width: column.width }}
                >
                  {isSortable ? (
                    // Real <button> gives keyboard (Enter/Space) + focus-visible for free.
                    <button
                      type="button"
                      onClick={() => handleSort(colKey)}
                      aria-label={`Sort by ${headerLabel(column)}`}
                      className={clsx(
                        'shell-hit flex items-center gap-1 w-full select-none hover:text-[var(--text-primary)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] rounded-sm',
                        column.align === 'center' && 'justify-center',
                        column.align === 'right' && 'justify-end'
                      )}
                    >
                      {headerInner}
                    </button>
                  ) : (
                    headerInner
                  )}
                </th>
              );
            })}
          </tr>
          {filterable && (
            <tr className="bg-[var(--bg-secondary)]">
              {selectable && <th className="px-2 py-1" aria-hidden="true" />}
              {columns.map((column) => {
                const colKey = String(column.key);
                const colLabel = headerLabel(column);
                return (
                  <th key={`filter-${colKey}`} scope="col" className="px-2 py-1">
                    <div className="relative">
                      <Search className="absolute left-1.5 top-1/2 -translate-y-1/2 w-3 h-3 text-[var(--text-muted)] pointer-events-none" />
                      <input
                        type="text"
                        placeholder="Filter..."
                        aria-label={`Filter ${colLabel} column`}
                        value={columnFilters[colKey] || ''}
                        onChange={(e) => handleFilterChange(colKey, e.target.value)}
                        className="w-full pl-6 pr-2 py-1 text-xs rounded border border-[var(--border-secondary)] bg-[var(--bg-primary)] text-[var(--text-primary)] placeholder-[var(--text-muted)] focus:outline-none focus:border-[var(--primary)]"
                      />
                    </div>
                  </th>
                );
              })}
            </tr>
          )}
        </thead>
        <tbody>
          {loading ? (
            <tr>
              <td
                colSpan={columns.length}
                className="px-4 py-8 text-center text-[var(--text-muted)]"
              >
                <div className="flex items-center justify-center gap-2">
                  <div className="spinner w-5 h-5 border-2 border-[var(--primary)] border-t-transparent rounded-full animate-spin" />
                  Loading...
                </div>
              </td>
            </tr>
          ) : sortedData.length === 0 ? (
            <tr>
              <td
                colSpan={columns.length}
                className="px-4 py-8 text-center text-[var(--text-muted)]"
              >
                {emptyMessage}
              </td>
            </tr>
          ) : (
            sortedData.map((row, index) => {
              const rowKey = typeof keyField === 'function'
                ? keyField(row, index)
                : String(row[keyField]);
              const isSelected = selectedRow && (
                typeof keyField === 'function'
                  ? keyField(row, index) === keyField(selectedRow, -1)
                  : row[keyField] === selectedRow[keyField]
              );
              const isRowSelected = selectable && selectedRows.includes(rowKey);
              return (
                <tr
                  key={rowKey}
                  className={clsx(
                    'border-b border-[var(--border-primary)] last:border-b-0',
                    striped && index % 2 === 1 && 'bg-[var(--bg-tertiary)]/50',
                    hoverable && 'hover:bg-[var(--bg-hover)] transition-colors',
                    onRowClick && 'cursor-pointer',
                    isSelected &&
                      'bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] hover:bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)]',
                    isRowSelected &&
                      'bg-[color-mix(in_srgb,var(--info)_10%,transparent)] hover:bg-[color-mix(in_srgb,var(--info)_20%,transparent)]'
                  )}
                  onClick={() => onRowClick?.(row)}
                >
                  {selectable && (
                    <td
                      data-label="Select"
                      className={clsx(
                        'text-center',
                        compact ? 'px-3 py-2 text-xs' : 'px-4 py-3 text-sm'
                      )}
                      onClick={(e) => {
                        e.stopPropagation();
                        handleToggleRow(rowKey);
                      }}
                    >
                      <button
                        type="button"
                        className="shell-hit flex items-center justify-center w-full hover:text-[var(--accent-text)] transition-colors"
                        title={isRowSelected ? 'Deselect row' : 'Select row'}
                        aria-label={isRowSelected ? 'Deselect row' : 'Select row'}
                        aria-pressed={isRowSelected}
                      >
                        {isRowSelected ? (
                          <CheckSquare className="w-4 h-4 text-[var(--accent-text)]" />
                        ) : (
                          <Square className="w-4 h-4" />
                        )}
                      </button>
                    </td>
                  )}
                  {columns.map((column) => {
                    const value = getValue(row, String(column.key));
                    return (
                      <td
                        key={String(column.key)}
                        data-label={headerLabel(column)}
                        className={clsx(
                          'text-[var(--text-primary)]',
                          compact ? 'px-3 py-2 text-xs' : 'px-4 py-3 text-sm',
                          column.align === 'center' && 'text-center',
                          column.align === 'right' && 'text-right',
                          column.className
                        )}
                      >
                        {column.render
                          ? column.render(value, row)
                          : formatValue(value)}
                      </td>
                    );
                  })}
                </tr>
              );
            })
          )}
        </tbody>
      </table>
    </div>
  );
}
