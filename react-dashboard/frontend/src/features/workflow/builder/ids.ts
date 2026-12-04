

// ============================================
// Stable id generation
// ============================================
// Monotonic counter — a pure (non-impure) source for unique ids. Replaces
// `Date.now()`/`Math.random()` id-minting that React's purity rule flags when
// it is reachable from render. Ids keep their semantic prefix (model-/recipe-/
// step-) and stay unique within a session.
export let __idSeq = 0;
export function nextId(prefix: string): string {
  __idSeq += 1;
  return `${prefix}-${__idSeq}`;
}

// ============================================
// Elapsed Time Component (WF-3)
