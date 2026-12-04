import { describe, it, expect } from 'vitest';
import { detectDataPresets, getPresetStyle, getPresetCategories, getPresetCategoryLabel, type SmartPreset } from '../dataPresetDetector';

describe('detectDataPresets', () => {
  it('returns empty array when no outcome column is set', () => {
    const result = detectDataPresets({
      outcomeColumn: null,
      dateColumn: 'date',
      groupColumn: null,
      rowCount: 1000,
      columnCount: 10,
    });
    expect(result).toEqual([]);
  });

  it('returns baseline preset when outcome is set', () => {
    const result = detectDataPresets({
      outcomeColumn: 'y',
      dateColumn: null,
      groupColumn: null,
      rowCount: 1000,
      columnCount: 5,
    });
    expect(result.some(p => p.id === 'baseline')).toBe(true);
  });

  it('returns time series presets when date column is set', () => {
    const result = detectDataPresets({
      outcomeColumn: 'demand',
      dateColumn: 'date',
      groupColumn: null,
      rowCount: 500,
      columnCount: 10,
    });
    const tsPresets = result.filter(p => p.category === 'timeseries');
    expect(tsPresets.length).toBeGreaterThanOrEqual(3);
    expect(tsPresets.some(p => p.id === 'ts-arima')).toBe(true);
    expect(tsPresets.some(p => p.id === 'ts-prophet')).toBe(true);
  });

  it('returns grouped presets when both date and group columns are set', () => {
    const result = detectDataPresets({
      outcomeColumn: 'demand',
      dateColumn: 'date',
      groupColumn: 'store',
      rowCount: 5000,
      columnCount: 15,
    });
    const groupedPresets = result.filter(p => p.category === 'grouped');
    expect(groupedPresets.length).toBeGreaterThanOrEqual(1);
    expect(groupedPresets.some(p => p.id === 'grouped-ts')).toBe(true);
  });

  it('returns ML presets when no date column is set', () => {
    const result = detectDataPresets({
      outcomeColumn: 'price',
      dateColumn: null,
      groupColumn: null,
      rowCount: 1000,
      columnCount: 20,
    });
    const mlPresets = result.filter(p => p.category === 'ml');
    expect(mlPresets.length).toBeGreaterThanOrEqual(2);
    expect(mlPresets.some(p => p.id === 'linear')).toBe(true);
    expect(mlPresets.some(p => p.id === 'ml-forest')).toBe(true);
  });

  it('excludes boosting presets for small datasets', () => {
    const result = detectDataPresets({
      outcomeColumn: 'y',
      dateColumn: null,
      groupColumn: null,
      rowCount: 100,
      columnCount: 5,
    });
    expect(result.some(p => p.id === 'ml-boosting')).toBe(false);
  });

  it('includes boosting presets for larger datasets', () => {
    const result = detectDataPresets({
      outcomeColumn: 'y',
      dateColumn: null,
      groupColumn: null,
      rowCount: 500,
      columnCount: 5,
    });
    expect(result.some(p => p.id === 'ml-boosting')).toBe(true);
  });

  it('results are sorted by priority', () => {
    const result = detectDataPresets({
      outcomeColumn: 'demand',
      dateColumn: 'date',
      groupColumn: 'group',
      rowCount: 5000,
      columnCount: 15,
    });
    for (let i = 1; i < result.length; i++) {
      expect(result[i].priority).toBeGreaterThanOrEqual(result[i - 1].priority);
    }
  });

  it('each preset has a valid template reference', () => {
    const result = detectDataPresets({
      outcomeColumn: 'y',
      dateColumn: 'date',
      groupColumn: 'group',
      rowCount: 10000,
      columnCount: 20,
    });
    for (const preset of result) {
      expect(preset.template).toBeDefined();
      expect(preset.template.id).toBe(preset.templateId);
      expect(preset.template.recipes.length).toBeGreaterThan(0);
      expect(preset.template.models.length).toBeGreaterThan(0);
    }
  });

  it('includes reason string in each preset', () => {
    const result = detectDataPresets({
      outcomeColumn: 'demand',
      dateColumn: 'date',
      groupColumn: null,
      rowCount: 1000,
      columnCount: 10,
    });
    for (const preset of result) {
      expect(preset.reason).toBeTruthy();
      expect(typeof preset.reason).toBe('string');
    }
  });

  it('excludes daily forecasting for very small datasets', () => {
    const result = detectDataPresets({
      outcomeColumn: 'y',
      dateColumn: 'date',
      groupColumn: null,
      rowCount: 50,
      columnCount: 5,
    });
    expect(result.some(p => p.id === 'ts-daily')).toBe(false);
  });
});

describe('getPresetStyle', () => {
  it('returns a non-empty string for each category', () => {
    const categories: SmartPreset['category'][] = ['baseline', 'timeseries', 'ml', 'grouped', 'advanced'];
    for (const cat of categories) {
      const style = getPresetStyle(cat);
      expect(style).toBeTruthy();
      expect(style).toContain('bg-');
      expect(style).toContain('text-');
    }
  });
});

describe('getPresetCategories', () => {
  it('returns unique categories in order', () => {
    const presets = [
      { category: 'baseline' },
      { category: 'timeseries' },
      { category: 'timeseries' },
      { category: 'ml' },
    ] as SmartPreset[];
    const cats = getPresetCategories(presets);
    expect(cats).toEqual(['baseline', 'timeseries', 'ml']);
  });
});

describe('getPresetCategoryLabel', () => {
  it('returns human-readable labels', () => {
    expect(getPresetCategoryLabel('baseline')).toBe('Baseline');
    expect(getPresetCategoryLabel('timeseries')).toBe('Time Series');
    expect(getPresetCategoryLabel('ml')).toBe('Machine Learning');
    expect(getPresetCategoryLabel('grouped')).toBe('Grouped/Panel');
    expect(getPresetCategoryLabel('advanced')).toBe('Advanced');
  });
});
