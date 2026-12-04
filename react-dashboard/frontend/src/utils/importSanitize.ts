/**
 * Sanitize a results-export JSON string so it can be parsed by JSON.parse.
 *
 * Legacy backend result files (pre-2026-05 serializer fix) contain bare
 * `NaN` / `Infinity` / `-Infinity` value tokens, which are invalid JSON and make
 * `JSON.parse` throw. This replaces those tokens — only in JSON *value* positions
 * (after `:`, `[`, `,`, or whitespace) — with `null`, so the dashboard's
 * Import-from-JSON flow is robust to stale artifacts. New runs already emit valid
 * JSON, so this is a no-op for them.
 *
 * The lookbehind on value-delimiters avoids corrupting legitimate string content
 * such as `"formula": "x ~ NaN_count"` (the `NaN` there is preceded by `"` or a
 * word char, not a delimiter, and `\b` boundaries prevent partial-word matches).
 */
export function sanitizeResultJson(raw: string): string {
  if (!raw) return raw;
  return raw.replace(/(?<=[:[,\s])-?\b(?:NaN|Infinity)\b/g, 'null');
}
