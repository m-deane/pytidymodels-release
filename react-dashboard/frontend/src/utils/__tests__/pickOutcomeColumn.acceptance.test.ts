import { describe, expect, test } from 'vitest';

import { SAMPLE_DATASETS, generateSampleDataset } from '../csvParser';
import { pickOutcomeColumn } from '../pickOutcomeColumn';

// Spec target-autopick AC1 (report 08, finding 6).
type Col = { name: string; dtype: string };
const cols = (spec: string): Col[] =>
  spec.split(',').map((pair) => {
    const [name, dtype] = pair.split(':');
    return { name, dtype };
  });

describe('AC1a: a column conventionally named as the outcome wins', () => {
  test.each([
    ['date:datetime64[ns],x1:float64,y:float64', 'y'],
    ['x1:float64,x2:float64,y:float64', 'y'],
    ['date:datetime64[ns],price:float64,price_lag1:float64,y:float64', 'y'],
    ['x:float64,y:float64', 'y'],
    ['a:float64,Y:float64', 'Y'],
    ['x1:float64,outcome:float64', 'outcome'],
    ['x1:float64,response:int64', 'response'],
  ])('%s -> %s', (spec, expected) => {
    expect(pickOutcomeColumn(cols(spec))).toBe(expected);
  });
});

describe('AC1b: existing picks are kept (guards; these already hold on main)', () => {
  test.each([
    ['date:datetime64[ns],region:object,sales:float64,price:float64,promo:int64', 'sales'],
    ['date:datetime64[ns],x1:float64,target:float64,totaltar:float64', 'target'],
    ['date:datetime64[ns],category:object,unit:object,value:float64,mean_production:float64', 'value'],
    ['date:datetime64[ns],country:object,refinery_kbd:float64,brent:float64', 'refinery_kbd'],
    ['name:object,city:object', null],
  ])('%s -> %s', (spec, expected) => {
    expect(pickOutcomeColumn(cols(spec))).toBe(expected);
  });

  const SAMPLE_PICKS: Record<string, string> = {
    'air_passengers.csv': 'passengers',
    'walmart_sales.csv': 'weekly_sales',
    'energy_demand.csv': 'demand_mw',
    'rossmann_store.csv': 'sales',
    'm5_sales.parquet': 'sales',
  };
  test.each(Object.entries(SAMPLE_PICKS))('sample %s keeps %s', (name, expected) => {
    expect(SAMPLE_DATASETS.some((s) => s.name === name)).toBe(true);
    expect(pickOutcomeColumn(generateSampleDataset(name).columnInfo)).toBe(expected);
  });
});
