/**
 * formulaSummary — compact formula rendering for the Recipe Studio strip.
 * Leaf module (no component exports) so RecipeStudio stays fast-refresh clean.
 */
/**
 * `y ~ a + b + c + d` → `y ~ a + b + 2 more`. Keeps the first two predictor
 * terms verbatim (so `.`, `I(x^2)` and interactions still read as written) and
 * counts the rest. Empty / malformed input is echoed as-is.
 */
export function summariseFormula(formula: string): string {
  const trimmed = formula.trim();
  const tilde = trimmed.indexOf('~');
  if (tilde < 0) return trimmed;
  const lhs = trimmed.slice(0, tilde).trim();
  const rhs = trimmed.slice(tilde + 1).trim();
  if (!rhs) return `${lhs} ~`;
  // Split on top-level "+" only (ignore "+" inside parentheses such as I(a+b)).
  const terms: string[] = [];
  let depth = 0;
  let current = '';
  for (const ch of rhs) {
    if (ch === '(') depth += 1;
    else if (ch === ')') depth = Math.max(0, depth - 1);
    if (ch === '+' && depth === 0) {
      terms.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  terms.push(current.trim());
  const clean = terms.filter(Boolean);
  if (clean.length <= 3) return `${lhs} ~ ${clean.join(' + ')}`;
  return `${lhs} ~ ${clean.slice(0, 2).join(' + ')} + ${clean.length - 2} more`;
}
