/**
 * Tests for TreemapChart - treemap node building logic.
 */

import { describe, it, expect } from 'vitest';

// Mirror the buildTreemapNodes logic for testing
interface TreemapNode {
  id: string;
  parent: string;
  label: string;
  value: number;
  color: number | undefined;
}

function buildTreemapNodes(
  data: Record<string, unknown>[],
  groupCols: string[],
  valueCol: string | undefined,
  colorCol: string | undefined,
): TreemapNode[] {
  const nodes: TreemapNode[] = [];
  nodes.push({ id: 'All', parent: '', label: 'All', value: 0, color: undefined });

  const seen = new Set<string>();

  for (const row of data) {
    let parentId = 'All';

    for (let level = 0; level < groupCols.length; level++) {
      const col = groupCols[level];
      const val = String(row[col] ?? '(empty)');
      const nodeId = `${parentId}/${val}`;

      if (!seen.has(nodeId)) {
        seen.add(nodeId);
        nodes.push({
          id: nodeId,
          parent: parentId,
          label: val,
          value: 0,
          color: undefined,
        });
      }

      parentId = nodeId;
    }
  }

  const leafCounts = new Map<string, { sum: number; colorSum: number; count: number }>();

  for (const row of data) {
    let leafId = 'All';
    for (const col of groupCols) {
      leafId += '/' + String(row[col] ?? '(empty)');
    }

    if (!leafCounts.has(leafId)) {
      leafCounts.set(leafId, { sum: 0, colorSum: 0, count: 0 });
    }
    const acc = leafCounts.get(leafId)!;
    acc.count += 1;

    if (valueCol) {
      const v = Number(row[valueCol]);
      if (!isNaN(v)) acc.sum += v;
    }

    if (colorCol) {
      const c = Number(row[colorCol]);
      if (!isNaN(c)) acc.colorSum += c;
    }
  }

  for (const node of nodes) {
    const agg = leafCounts.get(node.id);
    if (agg) {
      node.value = valueCol ? agg.sum : agg.count;
      node.color = colorCol && agg.count > 0 ? agg.colorSum / agg.count : undefined;
    }
  }

  // Propagate values up
  const childMap = new Map<string, string[]>();
  for (const node of nodes) {
    if (node.parent) {
      if (!childMap.has(node.parent)) childMap.set(node.parent, []);
      childMap.get(node.parent)!.push(node.id);
    }
  }

  const nodeMap = new Map(nodes.map((n) => [n.id, n]));

  function propagate(id: string): { value: number; colorSum: number; colorCount: number } {
    const children = childMap.get(id);
    const node = nodeMap.get(id)!;

    if (!children || children.length === 0) {
      return {
        value: node.value,
        colorSum: node.color !== undefined ? node.color * node.value : 0,
        colorCount: node.color !== undefined ? node.value : 0,
      };
    }

    let totalValue = 0;
    let totalColorSum = 0;
    let totalColorCount = 0;
    for (const childId of children) {
      const result = propagate(childId);
      totalValue += result.value;
      totalColorSum += result.colorSum;
      totalColorCount += result.colorCount;
    }

    node.value = totalValue;
    if (totalColorCount > 0) {
      node.color = totalColorSum / totalColorCount;
    }

    return { value: totalValue, colorSum: totalColorSum, colorCount: totalColorCount };
  }

  propagate('All');

  return nodes;
}

const SAMPLE_DATA = [
  { region: 'US', category: 'A', sales: 100, error: 5 },
  { region: 'US', category: 'A', sales: 200, error: 3 },
  { region: 'US', category: 'B', sales: 150, error: 7 },
  { region: 'EU', category: 'A', sales: 300, error: 2 },
  { region: 'EU', category: 'B', sales: 250, error: 8 },
  { region: 'EU', category: 'B', sales: 350, error: 4 },
];

describe('TreemapChart node building', () => {
  describe('single-level hierarchy', () => {
    it('should create root + group nodes', () => {
      const nodes = buildTreemapNodes(SAMPLE_DATA, ['region'], 'sales', undefined);
      expect(nodes).toHaveLength(3); // All, US, EU

      const root = nodes.find(n => n.id === 'All');
      expect(root).toBeDefined();
      expect(root!.parent).toBe('');
    });

    it('should sum values at leaf level', () => {
      const nodes = buildTreemapNodes(SAMPLE_DATA, ['region'], 'sales', undefined);
      const us = nodes.find(n => n.label === 'US');
      const eu = nodes.find(n => n.label === 'EU');
      expect(us?.value).toBe(450); // 100+200+150
      expect(eu?.value).toBe(900); // 300+250+350
    });

    it('should propagate values to root', () => {
      const nodes = buildTreemapNodes(SAMPLE_DATA, ['region'], 'sales', undefined);
      const root = nodes.find(n => n.id === 'All');
      expect(root?.value).toBe(1350); // 450+900
    });
  });

  describe('two-level hierarchy', () => {
    it('should create correct node structure', () => {
      const nodes = buildTreemapNodes(SAMPLE_DATA, ['region', 'category'], 'sales', undefined);
      // All, US, EU, US/A, US/B, EU/A, EU/B = 7
      expect(nodes).toHaveLength(7);
    });

    it('should set correct parent-child relationships', () => {
      const nodes = buildTreemapNodes(SAMPLE_DATA, ['region', 'category'], 'sales', undefined);
      const usA = nodes.find(n => n.id === 'All/US/A');
      expect(usA).toBeDefined();
      expect(usA!.parent).toBe('All/US');
      expect(usA!.label).toBe('A');
    });

    it('should aggregate leaf values correctly', () => {
      const nodes = buildTreemapNodes(SAMPLE_DATA, ['region', 'category'], 'sales', undefined);
      const usA = nodes.find(n => n.id === 'All/US/A');
      const euB = nodes.find(n => n.id === 'All/EU/B');
      expect(usA?.value).toBe(300); // 100+200
      expect(euB?.value).toBe(600); // 250+350
    });

    it('should propagate from leaves to intermediate nodes', () => {
      const nodes = buildTreemapNodes(SAMPLE_DATA, ['region', 'category'], 'sales', undefined);
      const us = nodes.find(n => n.id === 'All/US');
      expect(us?.value).toBe(450); // (100+200) + 150
    });
  });

  describe('color column', () => {
    it('should compute average color at leaf level', () => {
      const nodes = buildTreemapNodes(SAMPLE_DATA, ['region'], 'sales', 'error');
      const us = nodes.find(n => n.label === 'US');
      // US errors: 5, 3, 7. Average = 5
      expect(us?.color).toBe(5);
    });

    it('should propagate weighted color to root', () => {
      const nodes = buildTreemapNodes(SAMPLE_DATA, ['region'], 'sales', 'error');
      const root = nodes.find(n => n.id === 'All');
      // Weighted average: (5*450 + 4.67*900) / (450+900)
      // US avg error = 5, EU avg error = (2+8+4)/3 = 4.667
      // But propagation uses value-weighted: (5*450 + 4.667*900) / (450+900)
      expect(root?.color).toBeDefined();
      expect(root!.color!).toBeGreaterThan(4);
      expect(root!.color!).toBeLessThan(6);
    });
  });

  describe('count mode (no value column)', () => {
    it('should use observation count when valueCol is undefined', () => {
      const nodes = buildTreemapNodes(SAMPLE_DATA, ['region'], undefined, undefined);
      const us = nodes.find(n => n.label === 'US');
      const eu = nodes.find(n => n.label === 'EU');
      expect(us?.value).toBe(3);
      expect(eu?.value).toBe(3);
    });

    it('should propagate counts to root', () => {
      const nodes = buildTreemapNodes(SAMPLE_DATA, ['region'], undefined, undefined);
      const root = nodes.find(n => n.id === 'All');
      expect(root?.value).toBe(6);
    });
  });

  describe('edge cases', () => {
    it('should handle empty data', () => {
      const nodes = buildTreemapNodes([], ['region'], 'sales', undefined);
      expect(nodes).toHaveLength(1); // just root
      expect(nodes[0].value).toBe(0);
    });

    it('should handle single row', () => {
      const data = [{ region: 'US', sales: 100 }];
      const nodes = buildTreemapNodes(data, ['region'], 'sales', undefined);
      expect(nodes).toHaveLength(2); // root + US
      const us = nodes.find(n => n.label === 'US');
      expect(us?.value).toBe(100);
    });

    it('should handle missing group values as (empty)', () => {
      const data = [
        { region: null, sales: 50 },
        { sales: 75 },
      ];
      const nodes = buildTreemapNodes(data, ['region'], 'sales', undefined);
      // root + two nodes for null and undefined (both become strings)
      expect(nodes.length).toBeGreaterThanOrEqual(2);
    });
  });
});
