/**
 * L-P3-2 regression — Recipe Pipeline step cards must not expose any
 * unlabelled, non-functional controls to assistive tech.
 *
 * Phase 3 history: each step card originally had an unlabelled drag handle
 * (GripVertical) that rendered as a clickable-looking control with no
 * aria-label. Drag-reorder was not yet wired, so the handle was decorative
 * and hidden from the a11y tree via `aria-hidden="true"`.
 *
 * P1-8 (workflow-builder review 2026-06-14) LANDED real reorder: the inert
 * GripVertical was replaced with functional ↑/↓ buttons that drive the
 * `reorderStepsInRecipe` store path. As the original docstring anticipated,
 * the handle is now promoted to meaningful, labelled controls — so the
 * contract this file pins flips from "decorative handle hidden from a11y" to
 * "reorder controls are real and carry aria-labels". The phantom GripVertical
 * must no longer exist, and every icon-only button must still be labelled.
 *
 * The tests operate on source text (cheap, no React rendering) so we pin
 * the contract without booting the whole studio.
 */
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'fs';
import { join } from 'path';

const ROOT = join(__dirname, '..', '..');
// After the classic RecipeManager was removed, the step-card reorder controls
// (and the rest of the pipeline list) live in the studio's PipelineCanvas — the
// a11y contract pinned here moved with them, intact.
const CANVAS = join(ROOT, 'features', 'workflow', 'recipe', 'PipelineCanvas.tsx');

describe('L-P3-2: Recipe Pipeline step card reorder controls are labelled, not phantom', () => {
  it('PipelineCanvas no longer renders the inert GripVertical drag handle', () => {
    // P1-8 replaced the decorative GripVertical with functional ↑/↓ buttons.
    // The phantom handle must be gone — a clickable-looking control with no
    // behaviour is exactly the a11y smell this regression guards against.
    const src = readFileSync(CANVAS, 'utf8');
    expect(src).not.toContain('<GripVertical');
  });

  it('PipelineCanvas reorder buttons drive the reorder store path and carry aria-labels', () => {
    // The reorder controls must be real (wired to the store via the context
    // `reorderStep` → reorderStepsInRecipe) and labelled, not a disabled handle
    // pretending to be interactive.
    const src = readFileSync(CANVAS, 'utf8');
    expect(src).toContain('reorderStep');
    // ↑ and ↓ buttons each have a "Move … up" / "Move … down" aria-label.
    expect(src).toMatch(/aria-label=\{`Move \$\{step\.name\} up`\}/);
    expect(src).toMatch(/aria-label=\{`Move \$\{step\.name\} down`\}/);
  });

  it('icon-only buttons in the step-card renderers carry a label', () => {
    // JSX parsing with a regex is fiddly because onClick={() => ...} has a
    // `>` inside. We walk the source character-by-character to find each
    // `<button` opener, then track the nesting depth of `{...}` / `<...>`
    // to find the real end of the opener tag and the matching </button>.
    const ICON_PATTERN = /<(Trash2|Settings|Plus|ChefHat|Edit|Search|BookOpen|Eye|GripVertical|AlertCircle)\b[^>]*\/?>/;

    function extractButtonBlocks(src: string): Array<{ opener: string; children: string }> {
      const blocks: Array<{ opener: string; children: string }> = [];
      let i = 0;
      while (i < src.length) {
        const openIdx = src.indexOf('<button', i);
        if (openIdx < 0) break;
        // Walk forward balancing { and } until we hit a top-level `>`.
        let j = openIdx + '<button'.length;
        let braceDepth = 0;
        let openerEnd = -1;
        while (j < src.length) {
          const ch = src[j];
          if (ch === '{') braceDepth += 1;
          else if (ch === '}') braceDepth -= 1;
          else if (ch === '>' && braceDepth === 0) {
            openerEnd = j;
            break;
          }
          j += 1;
        }
        if (openerEnd < 0) break;
        // Self-closing?
        if (src[openerEnd - 1] === '/') {
          i = openerEnd + 1;
          continue; // no children
        }
        // Find matching </button> — buttons don't nest, so a naive search works.
        const closeIdx = src.indexOf('</button>', openerEnd);
        if (closeIdx < 0) break;
        const opener = src.slice(openIdx + '<button'.length, openerEnd);
        const children = src.slice(openerEnd + 1, closeIdx);
        blocks.push({ opener, children });
        i = closeIdx + '</button>'.length;
      }
      return blocks;
    }

    for (const path of [CANVAS]) {
      const src = readFileSync(path, 'utf8');
      const blocks = extractButtonBlocks(src);
      expect(blocks.length, `no <button> blocks found in ${path}`).toBeGreaterThan(0);

      let iconOnlyInspected = 0;
      for (const { opener, children } of blocks) {
        const hasAriaLabel = /\baria-label=/.test(opener);
        const hasTitle = /\btitle=/.test(opener);
        // Strip JSX comments and trim whitespace.
        const stripped = children.replace(/\{\/\*[\s\S]*?\*\/\}/g, '').trim();
        // "Icon-only" = starts with an icon tag and has no other text/JSX
        // outside it.
        const strippedNoIcon = stripped.replace(ICON_PATTERN, '').trim();
        const isIconOnly = ICON_PATTERN.test(stripped) && strippedNoIcon === '';
        if (!isIconOnly) continue;
        iconOnlyInspected += 1;
        expect(
          hasAriaLabel || hasTitle,
          `icon-only <button> in ${path} missing aria-label/title.\n  opener: ${opener
            .slice(0, 160)
            .trim()}\n  children: ${stripped.slice(0, 160).trim()}`,
        ).toBe(true);
      }
      // Sanity: at least one icon-only button got checked.
      expect(
        iconOnlyInspected,
        `no icon-only buttons inspected in ${path} — the heuristic may have drifted`,
      ).toBeGreaterThan(0);
    }
  });
});
