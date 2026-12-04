import { useEffect, useMemo, useState } from 'react';
import { AlertTriangle } from 'lucide-react';
import { checkExpectedSigns } from '../../api/signs';
import type { CoefficientRow } from '../../types/modelResults';

function declaredSign(value: unknown): -1 | 0 | 1 | null {
  if (value === -1 || value === 0 || value === 1) return value;
  return null;
}

/**
 * Warns when a linear coefficient disagrees with the expected sign.
 * The comparison is the library sign check, not a second copy of the rule.
 */
export function SignViolationBanner({ coefficients }: { coefficients: CoefficientRow[] }) {
  const [reported, setReported] = useState<string[]>([]);

  const request = useMemo(() => {
    const expected_signs: Record<string, -1 | 0 | 1> = {};
    const rows: { variable: string; coefficient: number | null }[] = [];
    for (const row of coefficients) {
      const sign = declaredSign(row.expected_sign);
      if (sign === null || !row.variable) continue;
      expected_signs[row.variable] = sign;
      const coefficient = typeof row.coefficient === 'number' ? row.coefficient : null;
      rows.push({ variable: row.variable, coefficient });
    }
    return { expected_signs, coefficients: rows };
  }, [coefficients]);

  const hasDeclaredSigns = Object.keys(request.expected_signs).length > 0;

  useEffect(() => {
    if (!hasDeclaredSigns) return undefined;
    let cancelled = false;
    checkExpectedSigns(request)
      .then((result) => {
        if (cancelled) return;
        setReported(result.rows.filter((row) => !row.consistent).map((row) => row.variable));
      })
      .catch(() => {
        if (cancelled) return;
        setReported(
          coefficients
            .filter((row) => row.sign_consistent === false && declaredSign(row.expected_sign) !== null)
            .map((row) => String(row.variable)),
        );
      });
    return () => {
      cancelled = true;
    };
  }, [request, coefficients, hasDeclaredSigns]);

  const violations = hasDeclaredSigns ? reported : [];
  if (violations.length === 0) return null;

  return (
    <div
      role="alert"
      data-testid="sign-violation-banner"
      className="mt-4 flex items-start gap-2 rounded-md border border-[var(--warning)] bg-[color-mix(in_srgb,var(--warning)_12%,transparent)] px-3 py-2 text-sm text-[var(--text-primary)]"
    >
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--warning)]" aria-hidden="true" />
      <p>
        Expected sign violated for {violations.join(', ')}. The fitted coefficient points the
        other way from the sign declared before the fit.
      </p>
    </div>
  );
}
