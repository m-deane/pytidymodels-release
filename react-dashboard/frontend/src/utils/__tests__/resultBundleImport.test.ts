import { describe, expect, it } from 'vitest';
import { classifyImportFiles, roleFromCsvName, roleFromHeaders } from '../resultBundleImport';
import { flattenSelectedFeatures } from '../selectedFeatures';

describe('roleFromCsvName', () => {
  it('maps save_result_bundle filenames', () => {
    expect(roleFromCsvName('outputs.csv')).toBe('outputs');
    expect(roleFromCsvName('coefficients.csv')).toBe('coefficients');
    expect(roleFromCsvName('stats.csv')).toBe('stats');
  });
});

describe('roleFromHeaders', () => {
  it('detects the three extract_outputs frames', () => {
    expect(roleFromHeaders(['date', 'actuals', 'fitted', 'forecast'])).toBe('outputs');
    expect(roleFromHeaders(['metric', 'value', 'split'])).toBe('stats');
    expect(roleFromHeaders(['variable', 'coefficient', 'std_error'])).toBe('coefficients');
  });
});

describe('classifyImportFiles', () => {
  it('splits json and csv by extension', () => {
    const json = new File(['{}'], 'run.json', { type: 'application/json' });
    const csv = new File(['a,b\n1,2'], 'outputs.csv', { type: 'text/csv' });
    const classified = classifyImportFiles([json, csv]);
    expect(classified.json.map((f) => f.name)).toEqual(['run.json']);
    expect(classified.csv.map((f) => f.name)).toEqual(['outputs.csv']);
  });
});

describe('flattenSelectedFeatures', () => {
  it('unions columns from a flat workflow rollup', () => {
    const rollup = {
      'recipe_linear_reg': {
        '0_StepSelectLasso': ['x1', 'x3'],
        '1_StepVif': ['x1', 'x2', 'x3'],
      },
    };
    expect(flattenSelectedFeatures(rollup, 'recipe_linear_reg').sort()).toEqual(['x1', 'x2', 'x3']);
  });

  it('picks the matching group for nested fits', () => {
    const rollup = {
      nested_wf: {
        A: { '0_StepSelectLasso': ['x1'] },
        B: { '0_StepSelectLasso': ['x2', 'x3'] },
      },
    };
    expect(flattenSelectedFeatures(rollup, 'nested_wf', 'B').sort()).toEqual(['x2', 'x3']);
  });
});
