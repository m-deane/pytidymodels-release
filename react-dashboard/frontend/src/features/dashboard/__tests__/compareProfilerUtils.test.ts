import { describe, expect, it } from 'vitest';
import {
  profilerModelsFromSelection,
  readingAt,
  type ProfilerCurvePoint,
} from '../compareProfilerUtils';

const curves: ProfilerCurvePoint[] = [
  { model_id: 'linear', values: [0, 0.5, 1], predictions: [1, 2, 3] },
  { model_id: 'forest', values: [0, 0.5, 1], predictions: [4, 4, 4] },
];

describe('compare profiler readings', () => {
  it('keeps the workflow id of each selected model', () => {
    const chosen = profilerModelsFromSelection(
      [
        { model_id: 'a | linear', wflow_id: 'linear', model: 'linear' },
        { model_id: 'b | forest', wflow_id: 'forest', model: 'forest' },
        { model_id: 'a | linear | again', wflow_id: 'linear', model: 'linear' },
      ],
      ['a | linear', 'b | forest'],
    );
    expect(chosen).toEqual([
      { id: 'linear', label: 'linear' },
      { id: 'forest', label: 'forest' },
    ]);
  });

  it('reads the backend prediction at the shared slider index', () => {
    const reading = readingAt(curves, { linear: 'Linear', forest: 'Forest' }, 2);
    expect(reading.featureValue).toBe(1);
    expect(reading.rows.map((row) => row.prediction)).toEqual([3, 4]);
    expect(reading.rows.map((row) => row.label)).toEqual(['Linear', 'Forest']);
  });
});
