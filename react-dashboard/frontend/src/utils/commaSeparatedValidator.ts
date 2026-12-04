/**
 * L-P3-3: validate comma-separated textbox inputs on step cards.
 *
 * The Recipe Pipeline exposes free-text inputs for list-of-ints params
 * like ``step_lag.lags`` ("1,7,14") and ``step_lead.leads`` ("1,7"). Before
 * this helper the input accepted any string (e.g. "1,3,abc") and the
 * garbled value propagated to Show-Code as a literal string, eventually
 * crashing the snippet at runtime.
 *
 * The helper performs a client-side regex check. Empty strings are
 * accepted (= "no value") so the input doesn't scream before the user
 * starts typing.
 *
 * The rule: optional leading sign-less digits, then any number of
 * `,<digits>` segments. Whitespace around the commas is tolerated. Empty
 * trailing commas are rejected.
 */
export interface CommaSeparatedIntValidation {
  valid: boolean;
  /** User-facing error message when invalid; undefined when valid. */
  error?: string;
  /** Parsed list of ints when valid; undefined otherwise. */
  parsed?: number[];
}

const COMMA_INT_LIST_RE = /^\d+(\s*,\s*\d+)*$/;

export function validateCommaSeparatedInts(
  raw: string | number[] | null | undefined,
  paramLabel: string = 'Value',
): CommaSeparatedIntValidation {
  // Defensive: persisted configs (curated presets, backend-sent templates)
  // can carry `lags`/`leads` as a raw number[] rather than the CSV string
  // this field otherwise expects. Coerce instead of crashing on `.trim()`.
  const raw_ = Array.isArray(raw) ? raw.join(',') : raw;
  // Empty → treat as "no value provided" (not an error); the backend
  // schema default kicks in.
  if (raw_ == null || raw_.trim() === '') {
    return { valid: true, parsed: [] };
  }
  const trimmed = raw_.trim();
  if (!COMMA_INT_LIST_RE.test(trimmed)) {
    return {
      valid: false,
      error: `${paramLabel} must be a comma-separated list of integers (e.g. "1,7,14"). Got: "${raw}"`,
    };
  }
  const parsed = trimmed.split(',').map((part) => Number.parseInt(part.trim(), 10));
  // Number.parseInt never returns NaN here because the regex has already
  // ensured every segment is digits-only, but guard defensively.
  if (parsed.some(Number.isNaN)) {
    return {
      valid: false,
      error: `${paramLabel} parsed to NaN — internal validation error`,
    };
  }
  return { valid: true, parsed };
}

/**
 * Parameter names whose free-text input is a comma-separated int list.
 * Anything else falls back to the existing string input with no
 * validation applied.
 */
export const COMMA_SEPARATED_INT_PARAMS: ReadonlySet<string> = new Set([
  'lags',
  'leads',
]);
