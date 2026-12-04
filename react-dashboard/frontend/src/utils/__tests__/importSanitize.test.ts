import { describe, it, expect } from 'vitest';
import { sanitizeResultJson } from '../importSanitize';

describe('sanitizeResultJson', () => {
  it('parses legacy bare NaN value tokens', () => {
    const raw = '{"a": NaN, "b": 1.5}';
    const parsed = JSON.parse(sanitizeResultJson(raw));
    expect(parsed.a).toBeNull();
    expect(parsed.b).toBe(1.5);
  });

  it('handles Infinity and -Infinity', () => {
    const raw = '{"x": Infinity, "y": -Infinity, "z": 0}';
    const parsed = JSON.parse(sanitizeResultJson(raw));
    expect(parsed.x).toBeNull();
    expect(parsed.y).toBeNull();
    expect(parsed.z).toBe(0);
  });

  it('handles NaN inside arrays', () => {
    const raw = '{"vals": [1, NaN, 3, -Infinity]}';
    const parsed = JSON.parse(sanitizeResultJson(raw));
    expect(parsed.vals).toEqual([1, null, 3, null]);
  });

  it('does NOT corrupt string content containing NaN as a word', () => {
    const raw = '{"formula": "y ~ NaN_count", "note": "Infinity pool"}';
    const parsed = JSON.parse(sanitizeResultJson(raw));
    expect(parsed.formula).toBe('y ~ NaN_count');
    expect(parsed.note).toBe('Infinity pool');
  });

  it('does not change already-valid JSON', () => {
    const raw = '{"a": null, "b": [1, 2, 3], "c": "hello"}';
    expect(sanitizeResultJson(raw)).toBe(raw);
  });

  it('is a no-op on empty input', () => {
    expect(sanitizeResultJson('')).toBe('');
  });

  it('handles NaN with no space after colon', () => {
    const raw = '{"a":NaN,"b":2}';
    const parsed = JSON.parse(sanitizeResultJson(raw));
    expect(parsed.a).toBeNull();
    expect(parsed.b).toBe(2);
  });
});
