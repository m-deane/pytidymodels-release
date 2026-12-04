/**
 * Virtual Scrolling Components - Usage Examples
 *
 * This file demonstrates how to use VirtualTable and VirtualList components
 * for efficient rendering of large datasets.
 */

import { useState } from 'react';
import { VirtualTable, type VirtualTableColumn } from '../components/VirtualTable';
import { VirtualList, SimpleListItem } from '../components/VirtualList';
import { Card } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { FileText, TrendingUp, Calendar } from 'lucide-react';

// ============================================================================
// Example 1: VirtualTable with Large Dataset
// ============================================================================

const SAMPLE_EPOCH_MS = 1_704_067_200_000;

function sampleUnit(index: number): number {
  const x = Math.sin(index * 12.9898) * 43758.5453;
  return x - Math.floor(x);
}

interface ModelResult {
  id: number;
  model_name: string;
  rmse: number;
  mae: number;
  r2: number;
  training_time: number;
  created_at: Date;
  status: 'completed' | 'failed' | 'running';
}

const TABLE_MODELS = ['linear_reg', 'random_forest', 'xgboost', 'prophet', 'arima'];
const TABLE_STATUSES: ModelResult['status'][] = ['completed', 'failed', 'running'];
const SAMPLE_MODEL_RESULTS: ModelResult[] = Array.from({ length: 10000 }, (_, i) => ({
  id: i + 1,
  model_name: TABLE_MODELS[i % TABLE_MODELS.length],
  rmse: sampleUnit(i + 1) * 10,
  mae: sampleUnit(i + 2) * 5,
  r2: sampleUnit(i + 3),
  training_time: sampleUnit(i + 4) * 100,
  created_at: new Date(SAMPLE_EPOCH_MS - sampleUnit(i + 5) * 10000000000),
  status: TABLE_STATUSES[i % TABLE_STATUSES.length],
}));

export function VirtualTableExample() {
  const data = SAMPLE_MODEL_RESULTS;

  // Define columns
  const columns: VirtualTableColumn<ModelResult>[] = [
    {
      key: 'id',
      header: 'ID',
      width: 80,
      align: 'right',
      sortable: true,
    },
    {
      key: 'model_name',
      header: 'Model',
      width: 150,
      sortable: true,
    },
    {
      key: 'rmse',
      header: 'RMSE',
      width: 120,
      align: 'right',
      sortable: true,
      render: (value) => (
        <span className="font-mono">{(value as number).toFixed(4)}</span>
      ),
    },
    {
      key: 'mae',
      header: 'MAE',
      width: 120,
      align: 'right',
      sortable: true,
      render: (value) => (
        <span className="font-mono">{(value as number).toFixed(4)}</span>
      ),
    },
    {
      key: 'r2',
      header: 'R²',
      width: 120,
      align: 'right',
      sortable: true,
      render: (value) => {
        const r2 = value as number;
        const color = r2 > 0.8 ? 'text-emerald-500' : r2 > 0.5 ? 'text-yellow-500' : 'text-red-500';
        return <span className={`font-mono ${color}`}>{r2.toFixed(4)}</span>;
      },
    },
    {
      key: 'training_time',
      header: 'Training Time (s)',
      width: 150,
      align: 'right',
      sortable: true,
      render: (value) => (
        <span className="font-mono">{(value as number).toFixed(2)}s</span>
      ),
    },
    {
      key: 'created_at',
      header: 'Created',
      width: 180,
      sortable: true,
      render: (value) => (
        <span className="text-xs">{(value as Date).toLocaleString()}</span>
      ),
    },
    {
      key: 'status',
      header: 'Status',
      width: 120,
      sortable: true,
      render: (value) => {
        const status = value as ModelResult['status'];
        const colors = {
          completed: 'bg-emerald-500/20 text-emerald-500',
          failed: 'bg-red-500/20 text-red-500',
          running: 'bg-blue-500/20 text-blue-500',
        };
        return (
          <span className={`px-2 py-1 rounded text-xs font-medium ${colors[status]}`}>
            {status}
          </span>
        );
      },
    },
  ];

  const [selectedRow, setSelectedRow] = useState<ModelResult | null>(null);

  return (
    <Card title="Virtual Table Example" subtitle="10,000 rows">
      <VirtualTable
        data={data}
        columns={columns}
        keyField="id"
        height={600}
        rowHeight={44}
        headerHeight={48}
        sortable
        resizable
        striped
        hoverable
        onRowClick={setSelectedRow}
        selectedRow={selectedRow}
        showScrollIndicator
        showRowCount
      />

      {selectedRow && (
        <div className="mt-4 p-4 bg-[var(--bg-tertiary)] rounded-lg">
          <h3 className="font-semibold mb-2">Selected Row</h3>
          <pre className="text-xs overflow-auto">
            {JSON.stringify(selectedRow, null, 2)}
          </pre>
        </div>
      )}
    </Card>
  );
}

// ============================================================================
// Example 2: VirtualList with Infinite Scroll
// ============================================================================

interface LogEntry {
  id: number;
  timestamp: Date;
  level: 'info' | 'warning' | 'error';
  message: string;
}

export function VirtualListExample() {
  const [items, setItems] = useState<LogEntry[]>(() => {
    return Array.from({ length: 100 }, (_, i) => ({
      id: i + 1,
      timestamp: new Date(Date.now() - Math.random() * 10000000000),
      level: (['info', 'warning', 'error'] as const)[Math.floor(Math.random() * 3)],
      message: `Log message #${i + 1}: ${Math.random().toString(36).substring(7)}`,
    }));
  });

  const [isLoadingMore, setIsLoadingMore] = useState(false);

  const handleLoadMore = () => {
    setIsLoadingMore(true);

    // Simulate API call
    setTimeout(() => {
      const newItems = Array.from({ length: 20 }, (_, i) => ({
        id: items.length + i + 1,
        timestamp: new Date(Date.now() - Math.random() * 10000000000),
        level: (['info', 'warning', 'error'] as const)[Math.floor(Math.random() * 3)],
        message: `Log message #${items.length + i + 1}: ${Math.random().toString(36).substring(7)}`,
      }));

      setItems((prev) => [...prev, ...newItems]);
      setIsLoadingMore(false);
    }, 1000);
  };

  const renderLogItem = (item: LogEntry) => {
    const levelColors = {
      info: 'text-blue-500',
      warning: 'text-yellow-500',
      error: 'text-red-500',
    };

    return (
      <SimpleListItem
        leftIcon={
          <div className={`w-2 h-2 rounded-full ${levelColors[item.level].replace('text-', 'bg-')}`} />
        }
        rightContent={
          <span className="text-xs text-[var(--text-muted)]">
            {item.timestamp.toLocaleTimeString()}
          </span>
        }
      >
        <div className="flex flex-col">
          <span className={`text-xs font-medium uppercase ${levelColors[item.level]}`}>
            {item.level}
          </span>
          <span className="text-sm mt-0.5 truncate">{item.message}</span>
        </div>
      </SimpleListItem>
    );
  };

  return (
    <Card title="Virtual List Example" subtitle={`${items.length} items`}>
      <VirtualList
        items={items}
        itemHeight={60}
        height={500}
        renderItem={renderLogItem}
        keyExtractor={(item) => `log-${item.id}`}
        hoverable
        infiniteScroll
        onLoadMore={handleLoadMore}
        loadMoreThreshold={200}
        isLoadingMore={isLoadingMore}
      />

      <div className="mt-4 flex gap-2">
        <Button
          size="sm"
          variant="outline"
          onClick={() => setItems(items.slice(0, 50))}
        >
          Reset to 50 items
        </Button>
        <Button
          size="sm"
          variant="outline"
          onClick={() => handleLoadMore()}
          disabled={isLoadingMore}
        >
          Load More
        </Button>
      </div>
    </Card>
  );
}

// ============================================================================
// Example 3: Simple Document List
// ============================================================================

interface Document {
  id: string;
  title: string;
  description: string;
  size: number;
  modified: Date;
}

const SAMPLE_DOCUMENTS: Document[] = Array.from({ length: 1000 }, (_, i) => ({
  id: `doc-${i + 1}`,
  title: `Document ${i + 1}`,
  description: `This is a sample document description for document ${i + 1}`,
  size: Math.floor(sampleUnit(i + 11) * 10000000),
  modified: new Date(SAMPLE_EPOCH_MS - sampleUnit(i + 12) * 10000000000),
}));

export function DocumentListExample() {
  const documents = SAMPLE_DOCUMENTS;

  const formatBytes = (bytes: number) => {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
  };

  const renderDocument = (doc: Document) => {
    return (
      <SimpleListItem
        leftIcon={<FileText className="w-5 h-5" />}
        rightContent={
          <div className="text-right">
            <div className="text-xs text-[var(--text-muted)]">
              {formatBytes(doc.size)}
            </div>
            <div className="text-xs text-[var(--text-muted)] mt-1">
              {doc.modified.toLocaleDateString()}
            </div>
          </div>
        }
      >
        <div className="flex flex-col min-w-0">
          <span className="font-medium truncate">{doc.title}</span>
          <span className="text-xs text-[var(--text-muted)] truncate mt-1">
            {doc.description}
          </span>
        </div>
      </SimpleListItem>
    );
  };

  return (
    <Card title="Document List" subtitle="1,000 documents">
      <VirtualList
        items={documents}
        itemHeight={68}
        height={500}
        renderItem={renderDocument}
        keyExtractor={(doc) => doc.id}
        hoverable
        onItemClick={(doc) => console.log('Clicked:', doc)}
      />
    </Card>
  );
}

// ============================================================================
// Example 4: Performance Metrics Table
// ============================================================================

interface Metric {
  timestamp: Date;
  cpu: number;
  memory: number;
  requests: number;
  latency: number;
}

const SAMPLE_METRICS: Metric[] = Array.from({ length: 5000 }, (_, i) => ({
  timestamp: new Date(SAMPLE_EPOCH_MS - i * 60000),
  cpu: sampleUnit(i + 21) * 100,
  memory: sampleUnit(i + 22) * 100,
  requests: Math.floor(sampleUnit(i + 23) * 1000),
  latency: sampleUnit(i + 24) * 500,
}));

export function MetricsTableExample() {
  const metrics = SAMPLE_METRICS;

  const columns: VirtualTableColumn<Metric>[] = [
    {
      key: 'timestamp',
      header: 'Time',
      width: 180,
      sortable: true,
      render: (value) => (
        <div className="flex items-center gap-2">
          <Calendar className="w-3 h-3 text-[var(--text-muted)]" />
          <span className="text-xs">{(value as Date).toLocaleString()}</span>
        </div>
      ),
    },
    {
      key: 'cpu',
      header: 'CPU %',
      width: 150,
      align: 'right',
      sortable: true,
      render: (value) => {
        const cpu = value as number;
        const color = cpu > 80 ? 'text-red-500' : cpu > 50 ? 'text-yellow-500' : 'text-emerald-500';
        return (
          <div className="flex items-center justify-end gap-2">
            <div className="flex-1 h-2 bg-[var(--bg-tertiary)] rounded-full overflow-hidden max-w-[80px]">
              <div
                className={`h-full ${color.replace('text-', 'bg-')}`}
                style={{ width: `${cpu}%` }}
              />
            </div>
            <span className={`font-mono text-xs ${color}`}>{cpu.toFixed(1)}%</span>
          </div>
        );
      },
    },
    {
      key: 'memory',
      header: 'Memory %',
      width: 150,
      align: 'right',
      sortable: true,
      render: (value) => {
        const mem = value as number;
        const color = mem > 80 ? 'text-red-500' : mem > 50 ? 'text-yellow-500' : 'text-emerald-500';
        return (
          <div className="flex items-center justify-end gap-2">
            <div className="flex-1 h-2 bg-[var(--bg-tertiary)] rounded-full overflow-hidden max-w-[80px]">
              <div
                className={`h-full ${color.replace('text-', 'bg-')}`}
                style={{ width: `${mem}%` }}
              />
            </div>
            <span className={`font-mono text-xs ${color}`}>{mem.toFixed(1)}%</span>
          </div>
        );
      },
    },
    {
      key: 'requests',
      header: 'Requests',
      width: 120,
      align: 'right',
      sortable: true,
      render: (value) => (
        <div className="flex items-center justify-end gap-2">
          <TrendingUp className="w-3 h-3 text-emerald-500" />
          <span className="font-mono">{(value as number).toLocaleString()}</span>
        </div>
      ),
    },
    {
      key: 'latency',
      header: 'Latency (ms)',
      width: 140,
      align: 'right',
      sortable: true,
      render: (value) => {
        const lat = value as number;
        const color = lat > 300 ? 'text-red-500' : lat > 100 ? 'text-yellow-500' : 'text-emerald-500';
        return <span className={`font-mono ${color}`}>{lat.toFixed(2)}ms</span>;
      },
    },
  ];

  return (
    <Card title="Performance Metrics" subtitle="5,000 data points">
      <VirtualTable
        data={metrics}
        columns={columns}
        keyField={(_row, index) => `metric-${index}`}
        height={600}
        rowHeight={48}
        headerHeight={50}
        sortable
        resizable
        striped
        hoverable
        showScrollIndicator
        showRowCount
      />
    </Card>
  );
}

// ============================================================================
// Combined Demo Component
// ============================================================================

export function VirtualScrollingDemo() {
  const [activeExample, setActiveExample] = useState<'table' | 'list' | 'docs' | 'metrics'>('table');

  return (
    <div className="p-6 space-y-6">
      <div className="flex gap-2">
        <Button
          variant={activeExample === 'table' ? 'primary' : 'outline'}
          onClick={() => setActiveExample('table')}
        >
          Model Results Table
        </Button>
        <Button
          variant={activeExample === 'list' ? 'primary' : 'outline'}
          onClick={() => setActiveExample('list')}
        >
          Log List (Infinite)
        </Button>
        <Button
          variant={activeExample === 'docs' ? 'primary' : 'outline'}
          onClick={() => setActiveExample('docs')}
        >
          Document List
        </Button>
        <Button
          variant={activeExample === 'metrics' ? 'primary' : 'outline'}
          onClick={() => setActiveExample('metrics')}
        >
          Metrics Table
        </Button>
      </div>

      {activeExample === 'table' && <VirtualTableExample />}
      {activeExample === 'list' && <VirtualListExample />}
      {activeExample === 'docs' && <DocumentListExample />}
      {activeExample === 'metrics' && <MetricsTableExample />}

      <Card title="Usage Tips">
        <div className="space-y-2 text-sm text-[var(--text-secondary)]">
          <p>• Virtual scrolling renders only visible rows for optimal performance</p>
          <p>• Supports datasets with 1,000+ rows without lag</p>
          <p>• Column sorting and resizing work seamlessly with virtualization</p>
          <p>• Infinite scroll automatically loads more items when scrolling near the bottom</p>
          <p>• Sticky headers remain visible during scroll</p>
          <p>• Scroll position indicator shows current position in large datasets</p>
        </div>
      </Card>
    </div>
  );
}
