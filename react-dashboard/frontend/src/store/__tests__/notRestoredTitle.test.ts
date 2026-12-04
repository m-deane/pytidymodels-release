import { describe, expect, it } from 'vitest';

import { notRestoredTitle } from '../resultsStore';

describe('notRestoredTitle', () => {
  const timestamp = new Date(2026, 10, 3, 14, 5, 0);
  const when = timestamp.toLocaleString();

  it('quotes a run the user named', () => {
    expect(notRestoredTitle({ name: 'Baseline', timestamp })).toBe('Run "Baseline" was not restored');
  });

  it('describes an unnamed run by its time, without repeating the word Run', () => {
    const title = notRestoredTitle({ name: `Run ${when}`, timestamp });
    expect(title).toBe(`The run from ${when} was not restored`);
    expect(title).not.toMatch(/Run "Run/);
  });

  it('treats a missing name the same way', () => {
    expect(notRestoredTitle({ name: '', timestamp })).toBe(`The run from ${when} was not restored`);
  });
});
