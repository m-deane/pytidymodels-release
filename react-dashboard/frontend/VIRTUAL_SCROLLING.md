# Virtual Scrolling Components

High-performance virtualized components for rendering large datasets (1000+ rows) efficiently in the React dashboard.

## Components

### 1. VirtualTable

A fully-featured virtualized table component with sorting, resizing, and efficient rendering.

**Features:**
- ✅ Virtual scrolling (only renders visible rows)
- ✅ Column sorting (ascending/descending/none)
- ✅ Column resizing with min/max constraints
- ✅ Sticky header
- ✅ Row selection
- ✅ Custom cell rendering
- ✅ Scroll position indicator
- ✅ Row count display
- ✅ Striped and hoverable rows
- ✅ Loading and empty states

**Props:**

```typescript
interface VirtualTableProps<T> {
  data: T[];                                    // Array of data rows
  columns: VirtualTableColumn<T>[];             // Column definitions
  keyField: keyof T | ((row: T, index: number) => string); // Unique key extractor
  rowHeight?: number;                           // Height of each row (default: 40px)
  headerHeight?: number;                        // Height of header (default: 44px)
  height?: number;                              // Total height (default: 600px)
  maxHeight?: string;                           // CSS max-height
  sortable?: boolean;                           // Enable sorting (default: true)
  resizable?: boolean;                          // Enable resizing (default: true)
  striped?: boolean;                            // Stripe rows (default: true)
  hoverable?: boolean;                          // Hoverable rows (default: true)
  onRowClick?: (row: T, index: number) => void; // Row click callback
  selectedRow?: T | null;                       // Currently selected row
  emptyMessage?: string;                        // Empty state message
  loading?: boolean;                            // Loading state
  className?: string;                           // Additional CSS classes
  showScrollIndicator?: boolean;                // Show scroll % (default: true)
  showRowCount?: boolean;                       // Show row count (default: true)
}

interface VirtualTableColumn<T> {
  key: keyof T | string;                        // Column key
  header: React.ReactNode;                      // Header content
  sortable?: boolean;                           // Column sortable (default: true)
  width?: number;                               // Initial width in pixels
  minWidth?: number;                            // Minimum width when resizing
  maxWidth?: number;                            // Maximum width when resizing
  resizable?: boolean;                          // Column resizable (default: true)
  align?: 'left' | 'center' | 'right';          // Text alignment
  render?: (value: unknown, row: T, index: number) => React.ReactNode; // Custom renderer
  className?: string;                           // Additional CSS classes
}
```

**Usage Example:**

```tsx
import { VirtualTable, VirtualTableColumn } from '@/components';

interface ModelResult {
  id: number;
  model_name: string;
  rmse: number;
  mae: number;
  r2: number;
}

function MyComponent() {
  const data: ModelResult[] = [...]; // 10,000+ rows

  const columns: VirtualTableColumn<ModelResult>[] = [
    {
      key: 'id',
      header: 'ID',
      width: 80,
      align: 'right',
    },
    {
      key: 'model_name',
      header: 'Model',
      width: 150,
    },
    {
      key: 'rmse',
      header: 'RMSE',
      width: 120,
      align: 'right',
      render: (value) => (
        <span className="font-mono">{(value as number).toFixed(4)}</span>
      ),
    },
    {
      key: 'r2',
      header: 'R²',
      width: 120,
      align: 'right',
      render: (value) => {
        const r2 = value as number;
        const color = r2 > 0.8 ? 'text-emerald-500' : 'text-red-500';
        return <span className={color}>{r2.toFixed(4)}</span>;
      },
    },
  ];

  return (
    <VirtualTable
      data={data}
      columns={columns}
      keyField="id"
      height={600}
      rowHeight={44}
      sortable
      resizable
      onRowClick={(row) => console.log(row)}
    />
  );
}
```

### 2. VirtualList

A simple virtualized list component for rendering large lists efficiently.

**Features:**
- ✅ Virtual scrolling
- ✅ Infinite scroll support
- ✅ Custom item rendering
- ✅ Hoverable items
- ✅ Item click handling
- ✅ Loading and empty states
- ✅ Load more indicator

**Props:**

```typescript
interface VirtualListProps<T> {
  items: T[];                                   // Array of items
  itemHeight: number;                           // Height of each item in pixels
  height?: number;                              // Container height (default: 600px)
  maxHeight?: string;                           // CSS max-height
  renderItem: (item: T, index: number) => React.ReactNode; // Item renderer
  keyExtractor: (item: T, index: number) => string; // Unique key extractor
  className?: string;                           // Additional CSS classes
  emptyMessage?: string;                        // Empty state message
  loading?: boolean;                            // Loading state
  onItemClick?: (item: T, index: number) => void; // Item click callback
  hoverable?: boolean;                          // Hoverable items
  overscan?: number;                            // Extra items to render (default: 5)
  infiniteScroll?: boolean;                     // Enable infinite scroll
  onLoadMore?: () => void;                      // Load more callback
  loadMoreThreshold?: number;                   // Distance from bottom to trigger load (px)
  isLoadingMore?: boolean;                      // Loading more state
}
```

**Usage Example:**

```tsx
import { VirtualList, SimpleListItem } from '@/components';

interface LogEntry {
  id: number;
  message: string;
  timestamp: Date;
}

function LogViewer() {
  const [logs, setLogs] = useState<LogEntry[]>([...]);

  const handleLoadMore = () => {
    // Fetch more logs
  };

  return (
    <VirtualList
      items={logs}
      itemHeight={60}
      height={500}
      renderItem={(log) => (
        <SimpleListItem
          leftIcon={<FileIcon />}
          rightContent={log.timestamp.toLocaleTimeString()}
        >
          <span>{log.message}</span>
        </SimpleListItem>
      )}
      keyExtractor={(log) => `log-${log.id}`}
      infiniteScroll
      onLoadMore={handleLoadMore}
      hoverable
    />
  );
}
```

### 3. SimpleListItem

A pre-built list item component for common use cases.

**Props:**

```typescript
interface SimpleListItemProps {
  children: React.ReactNode;      // Main content
  leftIcon?: React.ReactNode;     // Left icon or avatar
  rightContent?: React.ReactNode; // Right content (e.g., actions, timestamp)
  className?: string;             // Additional CSS classes
}
```

**Usage Example:**

```tsx
import { SimpleListItem } from '@/components';
import { FileText, MoreVertical } from 'lucide-react';

<SimpleListItem
  leftIcon={<FileText className="w-5 h-5" />}
  rightContent={
    <button><MoreVertical className="w-4 h-4" /></button>
  }
>
  <div className="flex flex-col">
    <span className="font-medium">Document.pdf</span>
    <span className="text-xs text-muted">Modified: 2 hours ago</span>
  </div>
</SimpleListItem>
```

## Hooks

### useVirtualScroll

Custom hook for implementing virtual scrolling logic.

**Usage:**

```typescript
import { useVirtualScroll } from '@/hooks';

function MyCustomVirtualComponent() {
  const {
    visibleItems,     // Indices of visible items
    totalHeight,      // Total height of all items
    offsetTop,        // Offset for first visible item
    scrollTop,        // Current scroll position
    scrollToIndex,    // Function to scroll to specific index
    onScrollHandler,  // Scroll event handler
    containerRef,     // Ref to attach to container
  } = useVirtualScroll({
    itemCount: 10000,
    itemHeight: 40,
    containerHeight: 600,
    overscan: 5,
  });

  return (
    <div
      ref={containerRef}
      style={{ height: 600, overflow: 'auto' }}
      onScroll={onScrollHandler}
    >
      <div style={{ height: totalHeight, position: 'relative' }}>
        <div style={{ transform: `translateY(${offsetTop}px)` }}>
          {visibleItems.map((index) => (
            <div key={index} style={{ height: 40 }}>
              Item {index}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
```

### useVariableHeightScroll

For variable-height items (more complex, uses binary search).

```typescript
import { useVariableHeightScroll } from '@/hooks';

const {
  visibleItems,
  totalHeight,
  offsetTop,
  getItemOffset,
  onScrollHandler,
  scrollToIndex,
  containerRef,
} = useVariableHeightScroll({
  itemCount: 1000,
  getItemHeight: (index) => index % 2 === 0 ? 60 : 80,
  containerHeight: 600,
  overscan: 3,
  estimatedItemHeight: 70,
});
```

## Performance Tips

### Optimal Configuration

```tsx
// For best performance:
<VirtualTable
  data={largeDataset}
  columns={columns}
  rowHeight={40}         // Fixed height for consistent rendering
  overscan={5}           // 5 extra rows above/below viewport
  height={600}           // Fixed container height
  sortable={true}        // Client-side sorting is fast
  resizable={true}       // No performance impact
/>
```

### Avoid These Patterns

```tsx
// ❌ Don't: Variable row heights (unless using VariableHeightList)
rowHeight={Math.random() * 100} // Bad!

// ❌ Don't: Heavy computations in render functions
render={(value, row) => {
  // Heavy computation on every render
  return expensiveFunction(value);
}}

// ✅ Do: Memoize expensive computations
const memoizedValue = useMemo(() => expensiveFunction(value), [value]);
```

### Memory Optimization

```tsx
// Use keyField efficiently
keyField="id"  // ✅ Use simple field

keyField={(row) => `${row.id}-${row.name}-${row.timestamp}`}  // ❌ Too complex
```

## Examples

See `/src/examples/VirtualScrollingExample.tsx` for comprehensive examples:

1. **VirtualTableExample** - 10,000 model results with sorting and resizing
2. **VirtualListExample** - Log viewer with infinite scroll
3. **DocumentListExample** - 1,000 documents with custom rendering
4. **MetricsTableExample** - 5,000 performance metrics with visualizations

## Browser Compatibility

- ✅ Chrome 90+
- ✅ Firefox 88+
- ✅ Safari 14+
- ✅ Edge 90+

## Known Limitations

1. **Fixed Row Height**: VirtualTable requires fixed row heights for optimal performance
2. **Memory**: Very large datasets (100,000+ rows) may still impact memory
3. **Initial Render**: First render of large datasets may take 100-200ms

## Future Enhancements

- [ ] Variable row heights in VirtualTable
- [ ] Row grouping and expandable rows
- [ ] Column pinning (freeze columns)
- [ ] Row virtualization + column virtualization
- [ ] Export to CSV/Excel
- [ ] Advanced filtering
- [ ] Drag-and-drop column reordering
- [ ] Multi-select rows
- [ ] Keyboard navigation

## Architecture

```
useVirtualScroll Hook
├── Calculates visible range
├── Manages scroll state
└── Provides scroll utilities

VirtualTable Component
├── Uses useVirtualScroll
├── Implements column sorting
├── Implements column resizing
└── Renders virtualized rows

VirtualList Component
├── Uses useVirtualScroll
├── Supports infinite scroll
└── Simpler API than VirtualTable
```

## Testing

The components handle edge cases:
- ✅ Empty data
- ✅ Single row
- ✅ Loading state
- ✅ Very large datasets (100,000+ rows)
- ✅ Rapid scrolling
- ✅ Window resize
- ✅ Dynamic data updates

## License

Part of the py-tidymodels React Dashboard project.
