/**
 * Split a Forecast tab horizon into the integer `horizon` field or the
 * phrase `h` field. Integers are capped at 365. Phrases are sent unchanged
 * so the backend can count 366 steps across 29 February.
 */

export function horizonFields(raw: string): { horizon?: number; h?: string } {
  const text = raw.trim();
  if (/^\d+$/.test(text)) {
    const horizon = Number(text);
    if (horizon < 1) {
      throw new Error(`horizon must be > 0, got ${horizon}`);
    }
    if (horizon > 365) {
      throw new Error(`horizon must be <= 365, got ${horizon}`);
    }
    return { horizon };
  }
  if (!text) {
    throw new Error('horizon must be > 0');
  }
  return { h: text };
}
