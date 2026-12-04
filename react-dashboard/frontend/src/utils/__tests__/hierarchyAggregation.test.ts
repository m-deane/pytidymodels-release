/**
 * Tests for hierarchy aggregation utilities.
 * Verifies exact parity with Plotly Dash implementation.
 */

import {
  addHierarchyColumns,
  transformModelIdsForGroupedAnalysis,
  aggregateByHierarchy,
  getHierarchyLabel,
  combineHierarchyPeriods,
  getAvailableHierarchyLevels,
  hasHierarchyColumns,
  OutputRow,
  OutputWithHierarchy,
} from '../hierarchyAggregation';

describe('hierarchyAggregation', () => {
  describe('addHierarchyColumns', () => {
    it('should add all hierarchy columns to data with dates', () => {
      const data: OutputRow[] = [
        { date: '2023-01-15', value: 100 },
        { date: '2023-06-20', value: 200 },
        { date: '2023-12-25', value: 300 },
      ];

      const result = addHierarchyColumns(data);

      expect(result).toHaveLength(3);

      // January
      expect(result[0].year).toBe(2023);
      expect(result[0].quarter).toBe('Q1');
      expect(result[0].month).toBe('2023-01');
      expect(result[0].month_label).toBe('Jan');
      expect(result[0].season).toBe('Winter');

      // June
      expect(result[1].year).toBe(2023);
      expect(result[1].quarter).toBe('Q2');
      expect(result[1].month).toBe('2023-06');
      expect(result[1].month_label).toBe('Jun');
      expect(result[1].season).toBe('Summer');

      // December
      expect(result[2].year).toBe(2023);
      expect(result[2].quarter).toBe('Q4');
      expect(result[2].month).toBe('2023-12');
      expect(result[2].month_label).toBe('Dec');
      expect(result[2].season).toBe('Winter');
    });

    it('should handle all seasons correctly', () => {
      const data: OutputRow[] = [
        { date: '2023-01-15', value: 1 }, // Winter
        { date: '2023-02-15', value: 2 }, // Winter
        { date: '2023-03-15', value: 3 }, // Spring
        { date: '2023-04-15', value: 4 }, // Spring
        { date: '2023-05-15', value: 5 }, // Spring
        { date: '2023-06-15', value: 6 }, // Summer
        { date: '2023-07-15', value: 7 }, // Summer
        { date: '2023-08-15', value: 8 }, // Summer
        { date: '2023-09-15', value: 9 }, // Fall
        { date: '2023-10-15', value: 10 }, // Fall
        { date: '2023-11-15', value: 11 }, // Fall
        { date: '2023-12-15', value: 12 }, // Winter
      ];

      const result = addHierarchyColumns(data);

      const seasons = result.map(r => r.season);
      expect(seasons).toEqual([
        'Winter', 'Winter',
        'Spring', 'Spring', 'Spring',
        'Summer', 'Summer', 'Summer',
        'Fall', 'Fall', 'Fall',
        'Winter',
      ]);
    });

    it('should handle all quarters correctly', () => {
      const data: OutputRow[] = [
        { date: '2023-01-15', value: 1 }, // Q1
        { date: '2023-04-15', value: 2 }, // Q2
        { date: '2023-07-15', value: 3 }, // Q3
        { date: '2023-10-15', value: 4 }, // Q4
      ];

      const result = addHierarchyColumns(data);

      expect(result.map(r => r.quarter)).toEqual(['Q1', 'Q2', 'Q3', 'Q4']);
    });

    it('should format week numbers with leading zeros', () => {
      const data: OutputRow[] = [
        { date: '2023-01-02', value: 1 }, // Week 1
        { date: '2023-01-09', value: 2 }, // Week 2
        { date: '2023-12-25', value: 3 }, // Week 52
      ];

      const result = addHierarchyColumns(data);

      expect(result[0].week).toBe('W01');
      expect(result[1].week).toBe('W02');
      expect(result[2].week).toMatch(/W5[0-3]/); // Week 52 or 53
    });

    it('should format month numbers with leading zeros', () => {
      const data: OutputRow[] = [
        { date: '2023-01-15', value: 1 },
        { date: '2023-09-15', value: 2 },
      ];

      const result = addHierarchyColumns(data);

      expect(result[0].month).toBe('2023-01');
      expect(result[1].month).toBe('2023-09');
    });

    it('should return original data if no date column', () => {
      const data = [
        { value: 100, name: 'test' },
        { value: 200, name: 'test2' },
      ];

      const result = addHierarchyColumns(data);

      expect(result).toEqual(data);
      expect(result[0]).not.toHaveProperty('year');
    });

    it('should return original data if empty array', () => {
      const data: OutputRow[] = [];
      const result = addHierarchyColumns(data);
      expect(result).toEqual([]);
    });

    it('should handle rows with missing dates gracefully', () => {
      const data = [
        { date: '2023-01-15', value: 100 },
        { date: null, value: 200 },
        { date: '2023-03-15', value: 300 },
      ];

      const result = addHierarchyColumns(data);

      expect(result).toHaveLength(3);
      expect(result[0].year).toBe(2023);
      expect(result[1]).not.toHaveProperty('year');
      expect(result[2].year).toBe(2023);
    });

    it('should handle invalid dates gracefully', () => {
      const data = [
        { date: '2023-01-15', value: 100 },
        { date: 'invalid-date', value: 200 },
        { date: '2023-03-15', value: 300 },
      ];

      const result = addHierarchyColumns(data);

      expect(result).toHaveLength(3);
      expect(result[0].year).toBe(2023);
      expect(result[1]).not.toHaveProperty('year');
      expect(result[2].year).toBe(2023);
    });

    it('should preserve all original columns', () => {
      const data: OutputRow[] = [
        { date: '2023-01-15', value: 100, model: 'test', extra: 'data' },
      ];

      const result = addHierarchyColumns(data);

      expect(result[0].value).toBe(100);
      expect(result[0].model).toBe('test');
      expect(result[0].extra).toBe('data');
      expect(result[0].year).toBe(2023);
    });
  });

  describe('transformModelIdsForGroupedAnalysis', () => {
    it('should transform 3-part model IDs to ALL format', () => {
      const modelIds = [
        'wflow_001 | group_a | linear_reg',
        'wflow_001 | group_b | linear_reg',
        'wflow_002 | group_a | rf',
      ];

      const result = transformModelIdsForGroupedAnalysis(modelIds);

      expect(result).toHaveLength(2);
      expect(result).toContain('wflow_001 | ALL | linear_reg');
      expect(result).toContain('wflow_002 | ALL | rf');
    });

    it('should transform 2-part model IDs to ALL format', () => {
      const modelIds = [
        'wflow_001 | linear_reg',
        'wflow_002 | rf',
      ];

      const result = transformModelIdsForGroupedAnalysis(modelIds);

      expect(result).toEqual([
        'wflow_001 | ALL | linear_reg',
        'wflow_002 | ALL | rf',
      ]);
    });

    it('should remove duplicates from same workflow different groups', () => {
      const modelIds = [
        'wflow_001 | group_a | linear_reg',
        'wflow_001 | group_b | linear_reg',
        'wflow_001 | group_c | linear_reg',
      ];

      const result = transformModelIdsForGroupedAnalysis(modelIds);

      expect(result).toHaveLength(1);
      expect(result[0]).toBe('wflow_001 | ALL | linear_reg');
    });

    it('should handle 1-part model IDs unchanged', () => {
      const modelIds = ['simple_model'];

      const result = transformModelIdsForGroupedAnalysis(modelIds);

      expect(result).toEqual(['simple_model']);
    });

    it('should handle mixed formats', () => {
      const modelIds = [
        'wflow_001 | group_a | linear_reg',
        'wflow_002 | rf',
        'simple_model',
      ];

      const result = transformModelIdsForGroupedAnalysis(modelIds);

      expect(result).toHaveLength(3);
      expect(result).toContain('wflow_001 | ALL | linear_reg');
      expect(result).toContain('wflow_002 | ALL | rf');
      expect(result).toContain('simple_model');
    });

    it('should use last part as model name for multi-part IDs', () => {
      const modelIds = [
        'wflow_001 | extra | group_a | linear_reg',
      ];

      const result = transformModelIdsForGroupedAnalysis(modelIds);

      expect(result[0]).toBe('wflow_001 | ALL | linear_reg');
    });

    it('should handle empty array', () => {
      const result = transformModelIdsForGroupedAnalysis([]);
      expect(result).toEqual([]);
    });
  });

  describe('aggregateByHierarchy', () => {
    it('should aggregate by month with mean values', () => {
      const data = addHierarchyColumns([
        { date: '2023-01-01', value: 100, rmse: 10 },
        { date: '2023-01-15', value: 200, rmse: 20 },
        { date: '2023-02-01', value: 300, rmse: 30 },
      ]);

      const result = aggregateByHierarchy(
        data,
        ['month'],
        ['value', 'rmse']
      );

      expect(result).toHaveLength(2);

      const jan = result.find(r => r.month === '2023-01');
      expect(jan?.value).toBe(150); // (100 + 200) / 2
      expect(jan?.rmse).toBe(15); // (10 + 20) / 2

      const feb = result.find(r => r.month === '2023-02');
      expect(feb?.value).toBe(300);
      expect(feb?.rmse).toBe(30);
    });

    it('should aggregate by multiple hierarchy levels', () => {
      const data = addHierarchyColumns([
        { date: '2023-01-01', value: 100 },
        { date: '2023-01-15', value: 200 },
        { date: '2023-02-01', value: 300 },
      ]);

      const result = aggregateByHierarchy(
        data,
        ['year', 'quarter'],
        ['value']
      );

      expect(result).toHaveLength(1);
      expect(result[0].year).toBe(2023);
      expect(result[0].quarter).toBe('Q1');
      expect(result[0].value).toBe(200); // (100 + 200 + 300) / 3
    });

    it('should aggregate with group columns', () => {
      const data = addHierarchyColumns([
        { date: '2023-01-01', model: 'A', value: 100 },
        { date: '2023-01-15', model: 'A', value: 200 },
        { date: '2023-01-01', model: 'B', value: 150 },
        { date: '2023-01-15', model: 'B', value: 250 },
      ]);

      const result = aggregateByHierarchy(
        data,
        ['month'],
        ['value'],
        ['model']
      );

      expect(result).toHaveLength(2);

      const modelA = result.find(r => r.model === 'A');
      expect(modelA?.value).toBe(150); // (100 + 200) / 2

      const modelB = result.find(r => r.model === 'B');
      expect(modelB?.value).toBe(200); // (150 + 250) / 2
    });

    it('should create combined period label', () => {
      const data = addHierarchyColumns([
        { date: '2023-01-01', value: 100 },
      ]);

      const result = aggregateByHierarchy(
        data,
        ['year', 'quarter', 'month'],
        ['value']
      );

      expect(result[0].period).toBe('2023 | Q1 | 2023-01');
    });

    it('should default to month if no hierarchy levels', () => {
      const data = addHierarchyColumns([
        { date: '2023-01-01', value: 100 },
        { date: '2023-01-15', value: 200 },
      ]);

      const result = aggregateByHierarchy(
        data,
        [],
        ['value']
      );

      expect(result).toHaveLength(1);
      expect(result[0].month).toBe('2023-01');
      expect(result[0].value).toBe(150);
    });

    it('should return original data if no valid value columns', () => {
      const data = addHierarchyColumns([
        { date: '2023-01-01', value: 100 },
      ]);

      const result = aggregateByHierarchy(
        data,
        ['month'],
        ['nonexistent_column']
      );

      expect(result).toEqual(data);
    });

    it('should return original data if no valid groupers', () => {
      const data = [
        { value: 100 },
        { value: 200 },
      ];

      const result = aggregateByHierarchy(
        data as unknown as OutputWithHierarchy[],
        ['month'], // Month doesn't exist in data
        ['value']
      );

      expect(result).toEqual(data);
    });

    it('should handle null values in aggregation', () => {
      const data = addHierarchyColumns([
        { date: '2023-01-01', value: 100 },
        { date: '2023-01-15', value: null },
        { date: '2023-01-20', value: 200 },
      ]);

      const result = aggregateByHierarchy(
        data,
        ['month'],
        ['value']
      );

      expect(result[0].value).toBe(150); // (100 + 200) / 2, ignores null
    });

    it('should handle NaN values in aggregation', () => {
      const data = addHierarchyColumns([
        { date: '2023-01-01', value: 100 },
        { date: '2023-01-15', value: NaN },
        { date: '2023-01-20', value: 200 },
      ]);

      const result = aggregateByHierarchy(
        data,
        ['month'],
        ['value']
      );

      expect(result[0].value).toBe(150); // (100 + 200) / 2, ignores NaN
    });

    it('should aggregate by season', () => {
      const data = addHierarchyColumns([
        { date: '2023-01-15', value: 100 }, // Winter
        { date: '2023-02-15', value: 200 }, // Winter
        { date: '2023-06-15', value: 300 }, // Summer
      ]);

      const result = aggregateByHierarchy(
        data,
        ['season'],
        ['value']
      );

      expect(result).toHaveLength(2);

      const winter = result.find(r => r.season === 'Winter');
      expect(winter?.value).toBe(150);

      const summer = result.find(r => r.season === 'Summer');
      expect(summer?.value).toBe(300);
    });

    it('should aggregate by week', () => {
      const data = addHierarchyColumns([
        { date: '2023-01-02', value: 100 },
        { date: '2023-01-03', value: 200 },
        { date: '2023-01-09', value: 300 },
      ]);

      const result = aggregateByHierarchy(
        data,
        ['week'],
        ['value']
      );

      expect(result).toHaveLength(2);
    });
  });

  describe('getHierarchyLabel', () => {
    it('should return human-readable labels', () => {
      expect(getHierarchyLabel('year')).toBe('Year');
      expect(getHierarchyLabel('quarter')).toBe('Quarter');
      expect(getHierarchyLabel('month')).toBe('Month');
      expect(getHierarchyLabel('month_label')).toBe('Month');
      expect(getHierarchyLabel('week')).toBe('Week');
      expect(getHierarchyLabel('season')).toBe('Season');
      expect(getHierarchyLabel('split')).toBe('Split');
    });

    it('should return original string for unknown levels', () => {
      expect(getHierarchyLabel('custom_level')).toBe('custom_level');
    });
  });

  describe('combineHierarchyPeriods', () => {
    it('should combine multiple hierarchy levels', () => {
      const row: Partial<OutputWithHierarchy> = {
        year: 2023,
        quarter: 'Q1',
        month: '2023-01',
        date: '2023-01-15',
      };

      const result = combineHierarchyPeriods(['year', 'quarter', 'month'], row);

      expect(result).toBe('2023 | Q1 | 2023-01');
    });

    it('should skip null/undefined values', () => {
      const row: Partial<OutputWithHierarchy> = {
        year: 2023,
        quarter: undefined,
        month: '2023-01',
        date: '2023-01-15',
      };

      const result = combineHierarchyPeriods(['year', 'quarter', 'month'], row);

      expect(result).toBe('2023 | 2023-01');
    });

    it('should return empty string if no valid values', () => {
      const row: Partial<OutputWithHierarchy> = {
        date: '2023-01-15',
      };

      const result = combineHierarchyPeriods(['year', 'quarter'], row);

      expect(result).toBe('');
    });

    it('should handle single level', () => {
      const row: Partial<OutputWithHierarchy> = {
        year: 2023,
        date: '2023-01-15',
      };

      const result = combineHierarchyPeriods(['year'], row);

      expect(result).toBe('2023');
    });
  });

  describe('getAvailableHierarchyLevels', () => {
    it('should return all available hierarchy levels', () => {
      const data = addHierarchyColumns([
        { date: '2023-01-15', value: 100 },
      ]);

      const levels = getAvailableHierarchyLevels(data);

      expect(levels).toContain('year');
      expect(levels).toContain('quarter');
      expect(levels).toContain('month');
      expect(levels).toContain('month_label');
      expect(levels).toContain('week');
      expect(levels).toContain('season');
    });

    it('should not include split if not present', () => {
      const data = addHierarchyColumns([
        { date: '2023-01-15', value: 100 },
      ]);

      const levels = getAvailableHierarchyLevels(data);

      expect(levels).not.toContain('split');
    });

    it('should include split if present', () => {
      const data = addHierarchyColumns([
        { date: '2023-01-15', value: 100, split: 'train' },
      ]);

      const levels = getAvailableHierarchyLevels(data);

      expect(levels).toContain('split');
    });

    it('should return empty array for empty data', () => {
      const levels = getAvailableHierarchyLevels([]);
      expect(levels).toEqual([]);
    });

    it('should return empty array for data without hierarchy', () => {
      const data = [{ value: 100 }];
      const levels = getAvailableHierarchyLevels(data);
      expect(levels).toEqual([]);
    });
  });

  describe('hasHierarchyColumns', () => {
    it('should return true if data has hierarchy columns', () => {
      const data = addHierarchyColumns([
        { date: '2023-01-15', value: 100 },
      ]);

      expect(hasHierarchyColumns(data)).toBe(true);
    });

    it('should return false if data has no hierarchy columns', () => {
      const data = [{ value: 100 }];
      expect(hasHierarchyColumns(data)).toBe(false);
    });

    it('should return false for empty data', () => {
      expect(hasHierarchyColumns([])).toBe(false);
    });

    it('should return false for null/undefined data', () => {
      expect(hasHierarchyColumns(null as unknown as Record<string, unknown>[])).toBe(false);
      expect(hasHierarchyColumns(undefined as unknown as Record<string, unknown>[])).toBe(false);
    });
  });
});
