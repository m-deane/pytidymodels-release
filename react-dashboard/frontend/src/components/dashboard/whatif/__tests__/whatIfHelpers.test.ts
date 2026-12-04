import { describe, it, expect } from 'vitest';
import { deltaToShow, isOutsideTrainingRange, numberBoxText, parseTypedNumber } from '../whatIfHelpers';

describe('numberBoxText', () => {
  it('keeps a stored value as it is and trims a dragged one to four decimals', () => {
    expect(numberBoxText(74.67)).toBe('74.67');
    expect(numberBoxText(80)).toBe('80');
    expect(numberBoxText(75.12010000000001)).toBe('75.1201');
    expect(numberBoxText(-0.25)).toBe('-0.25');
    expect(numberBoxText(Number.NaN)).toBe('');
  });
});

describe('parseTypedNumber', () => {
  it('reads a finished number and nothing else', () => {
    expect(parseTypedNumber('80')).toBe(80);
    expect(parseTypedNumber(' -0.5 ')).toBe(-0.5);
    expect(parseTypedNumber('')).toBeNull();
    expect(parseTypedNumber('-')).toBeNull();
    expect(parseTypedNumber('abc')).toBeNull();
  });
});

describe('isOutsideTrainingRange', () => {
  it('is true only beyond the training minimum or maximum', () => {
    expect(isOutsideTrainingRange(80, 17.99, 121.06)).toBe(false);
    expect(isOutsideTrainingRange(17.99, 17.99, 121.06)).toBe(false);
    expect(isOutsideTrainingRange(150, 17.99, 121.06)).toBe(true);
    expect(isOutsideTrainingRange(5, 17.99, 121.06)).toBe(true);
  });
});

describe('deltaToShow', () => {
  it('reports no change while no input differs from its baseline', () => {
    // The two numbers an untouched page was showing: 521.614 against 521.616.
    expect(deltaToShow(-0.0020737530097676427, 0)).toBe(0);
  });

  it('passes the change through once an input has moved', () => {
    expect(deltaToShow(-3.793, 1)).toBe(-3.793);
    expect(deltaToShow(0, 2)).toBe(0);
  });

  it('keeps a missing delta missing', () => {
    expect(deltaToShow(null, 0)).toBeNull();
    expect(deltaToShow(null, 3)).toBeNull();
  });
});
