/**
 * Quick Start Guide - Virtual Scrolling Components
 *
 * This file shows the simplest way to get started with virtual scrolling.
 */

import { VirtualTable, type VirtualTableColumn } from '../components/VirtualTable';
import { VirtualList, SimpleListItem } from '../components/VirtualList';

// ============================================================================
// Example 1: Minimal VirtualTable
// ============================================================================

interface Product {
  id: number;
  name: string;
  price: number;
}

function sampleUnit(index: number): number {
  const x = Math.sin(index * 12.9898) * 43758.5453;
  return x - Math.floor(x);
}

const SAMPLE_PRODUCTS: Product[] = Array.from({ length: 1000 }, (_, i) => ({
  id: i + 1,
  name: `Product ${i + 1}`,
  price: sampleUnit(i + 1) * 100,
}));

export function MinimalTableExample() {
  const products = SAMPLE_PRODUCTS;

  // Define columns
  const columns: VirtualTableColumn<Product>[] = [
    { key: 'id', header: 'ID', width: 80 },
    { key: 'name', header: 'Name', width: 200 },
    { key: 'price', header: 'Price', width: 120, align: 'right' },
  ];

  // Render
  return (
    <VirtualTable
      data={products}
      columns={columns}
      keyField="id"
      height={600}
    />
  );
}

// ============================================================================
// Example 2: Minimal VirtualList
// ============================================================================

interface Message {
  id: string;
  text: string;
}

export function MinimalListExample() {
  // Your data
  const messages: Message[] = Array.from({ length: 1000 }, (_, i) => ({
    id: `msg-${i}`,
    text: `Message ${i + 1}`,
  }));

  // Render
  return (
    <VirtualList
      items={messages}
      itemHeight={50}
      height={600}
      renderItem={(msg) => (
        <SimpleListItem>
          <span>{msg.text}</span>
        </SimpleListItem>
      )}
      keyExtractor={(msg) => msg.id}
    />
  );
}

// ============================================================================
// Example 3: With Custom Styling
// ============================================================================

const SAMPLE_STYLED_ROWS = Array.from({ length: 5000 }, (_, i) => ({
  id: i,
  status: i % 3 === 0 ? 'active' : i % 3 === 1 ? 'pending' : 'inactive',
  value: sampleUnit(i + 17) * 100,
}));

export function StyledTableExample() {
  const data = SAMPLE_STYLED_ROWS;

  const columns: VirtualTableColumn<typeof data[0]>[] = [
    {
      key: 'id',
      header: 'ID',
      width: 100,
    },
    {
      key: 'status',
      header: 'Status',
      width: 120,
      render: (value) => {
        const status = value as string;
        const colors: Record<string, string> = {
          active: 'bg-emerald-500/20 text-emerald-500',
          pending: 'bg-yellow-500/20 text-yellow-500',
          inactive: 'bg-gray-500/20 text-gray-500',
        };
        return (
          <span className={`px-2 py-1 rounded text-xs ${colors[status]}`}>
            {status}
          </span>
        );
      },
    },
    {
      key: 'value',
      header: 'Value',
      width: 150,
      align: 'right',
      render: (value) => (
        <span className="font-mono text-emerald-500">
          ${(value as number).toFixed(2)}
        </span>
      ),
    },
  ];

  return (
    <VirtualTable
      data={data}
      columns={columns}
      keyField="id"
      height={600}
      sortable
      resizable
    />
  );
}

// ============================================================================
// Import Paths Reference
// ============================================================================

/*
// Direct imports (recommended):
import { VirtualTable, type VirtualTableColumn } from '../components/VirtualTable';
import { VirtualList, SimpleListItem } from '../components/VirtualList';

// Or via index (if using components/index.ts):
import { VirtualTable, VirtualList, SimpleListItem } from '../components';
import type { VirtualTableColumn, VirtualListProps } from '../components';

// Hook imports:
import { useVirtualScroll } from '../hooks/useVirtualScroll';

// Or via index (if using hooks/index.ts):
import { useVirtualScroll } from '../hooks';
*/
