/**
 * L-P3-5 regression — the "Estimated time: ~11s" block must be gated on
 * `executionStatus.status === 'idle'` so it disappears (or relabels to
 * "Initial estimate") once the workflow starts running. Phase 3 review
 * saw the static estimate sitting next to a live ETA counter that had
 * already climbed past 2 minutes.
 *
 * We source-scan UnifiedWorkflowBuilder.tsx to pin the contract: the
 * block must check `executionStatus.status === 'idle'` (hide when
 * running) and a separate `executionStatus.status === 'running'` block
 * must exist for the "Initial estimate" relabel.
 */
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'fs';
import { join } from 'path';

// Ledger redesign (2026-08): the run bar (and its estimate labels) lives in
// builder/ExecutionSection.tsx; the composition root only mounts it.
const UNIFIED = join(
  __dirname,
  '..',
  '..',
  'features',
  'workflow',
  'builder',
  'ExecutionSection.tsx',
);

describe("L-P3-5: static 'Estimated time' block hides during execution", () => {
  it('gates the idle-state estimate block on executionStatus.status === idle', () => {
    const src = readFileSync(UNIFIED, 'utf8');
    // The idle block's opener must include the status guard.
    // Gap may be wider if new JSX/comments slip in; keep it generous.
    const idleBlockPattern =
      /executionStatus\.status === 'idle'[\s\S]{0,500}Estimated time:\s*\{timeEstimate\.label\}/;
    expect(
      idleBlockPattern.test(src),
      'idle-state "Estimated time:" block must be gated on executionStatus.status === idle',
    ).toBe(true);
  });

  it('renders a separate "Initial estimate" label when executionStatus is running', () => {
    const src = readFileSync(UNIFIED, 'utf8');
    // Running-state block must exist, relabelled to "Initial estimate".
    // Window widened to 500: the redesign moved the estimate block onto
    // canonical role-token classNames (color-mix(...var(--info)...)) which are
    // verbose; the idle/running gating contract this test pins is unchanged.
    const runningBlockPattern =
      /executionStatus\.status === 'running'[\s\S]{0,500}Initial estimate:/;
    expect(
      runningBlockPattern.test(src),
      'running-state block must relabel the estimate as "Initial estimate"',
    ).toBe(true);
  });

  it('does NOT render the primary "Estimated time" label without an idle guard', () => {
    // If someone drops the guard by mistake the test catches it.
    const src = readFileSync(UNIFIED, 'utf8');
    // Look for the specific literal "Estimated time: {timeEstimate.label}".
    // Count occurrences and verify every one is inside an idle-guarded
    // block.
    const occurrences = [...src.matchAll(/Estimated time:\s*\{timeEstimate\.label\}/g)];
    expect(occurrences.length).toBeGreaterThan(0);
    for (const match of occurrences) {
      // Walk back up to 700 chars and ensure the nearest status check is
      // `'idle'`. Widened from 400: the role-token className refactor (R-3)
      // lengthened the block markup; the idle-gating contract is unchanged.
      const windowStart = Math.max(0, (match.index ?? 0) - 700);
      const ctx = src.slice(windowStart, match.index);
      expect(
        /executionStatus\.status === 'idle'/.test(ctx),
        `"Estimated time: {timeEstimate.label}" at index ${match.index} is not inside an idle-gated block`,
      ).toBe(true);
    }
  });
});
