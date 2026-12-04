# Frontend Security Audit — Agent 3

**Scope**: `react-dashboard/frontend/src/` + `react-dashboard/backend/middleware/security_headers.py`
**Date**: 2026-05-26
**TypeScript check**: `npx tsc --noEmit` — PASS (0 errors)

---

## FINDING F-1: dangerouslySetInnerHTML in LiveCodePreview — custom highlighter with escapeHtml

**Severity**: LOW
**File**: `react-dashboard/frontend/src/components/workflow/LiveCodePreview.tsx:374`
**Scenario**: `highlighted` is produced by a custom tokenizer (`highlightLine()`) that wraps every token in `<span>` tags. All token text flows through `escapeHtml()` (which escapes `&`, `<`, `>`), so injection via the Python code text itself is blocked. The input (`section.code`) is generated entirely by `codeGenerator.ts` from the Zustand store — it is not user-typed HTML. No path exists for arbitrary HTML injection through this surface.
**Status**: NO ACTION NEEDED. `escapeHtml()` is applied to every text fragment before insertion. DOMPurify is not in `package.json` (`grep dompurify package.json` returned nothing), so it cannot be added per the no-new-packages constraint. The defence-in-depth recommendation would be to add DOMPurify as a future improvement, but the current implementation is safe because the HTML is entirely constructor-controlled, not user-supplied.

---

## FINDING F-2: Missing CSP directives — object-src, base-uri, form-action

**Severity**: LOW (defence-in-depth gap)
**File**: `react-dashboard/backend/middleware/security_headers.py:58-66`
**Scenario**: Without `object-src 'none'`, a browser plugin or injected `<object>`/`<embed>` tag could load Flash or plugin content from any origin. Without `base-uri 'self'`, an injected `<base href="https://evil.com">` tag would redirect all relative URLs in the page to an attacker-controlled origin, enabling resource hijacking. Without `form-action 'self'`, a `<form action="https://attacker.com">` injection could exfiltrate form data cross-origin — relevant if an XSS ever lands.
**Status**: FIXED. Three directives added to `_build_csp()`:
```python
"object-src 'none'; "
"base-uri 'self'; "
"form-action 'self'; "
```
These additions are safe: the dashboard has no `<object>`/`<embed>` elements, no `<base>` tag, and all forms post to relative `/api` paths.

---

## FINDING F-3: localStorage sensitive data audit — CLEAN

**Severity**: N/A (no issue found)
**Files**: All stores in `react-dashboard/frontend/src/store/`

The following keys are persisted to localStorage:

| Key | Store | Data |
|-----|-------|------|
| `workflow-storage` | workflowStore | Column roles, recipe config, model types/params, CV settings, workflow history (run names, durations, metric names). No credentials, tokens, or PII. CSV data itself is explicitly stripped via `partialize`. |
| `dashboard-filters` | dashboardFilterStore | Selected model names, date ranges, metric names, group names. All opaque identifiers from the user's own dataset. |
| `results-storage` | resultsStore | `activeResultId` (UUID), saved filter state, BestN config. Full result data is explicitly NOT persisted (`partialize` excludes `results`). |
| `table-widths-*` | VirtualTable | Column pixel widths per table. |
| `recipe-templates` / `workflow-templates` | UnifiedWorkflowBuilder | Recipe/workflow configuration JSON (model names, step params). No credentials. |
| `decimal-precision` | numberFormat | Integer (decimal places). |
| `custom-dashboard-views` | CustomViewManager | View layout config. |
| `theme-storage` | themeStore | Theme name string. |
| `i18next*` | i18n | Language code. |

**Conclusion**: No API keys, bearer tokens, passwords, session tokens, or PII are written to localStorage. The design is appropriate for a local-use tool.

---

## FINDING F-4: npm audit — HIGH severity vulnerabilities

**Severity**: HIGH (runtime: axios, react-router; dev-only: vite, rollup, minimatch, picomatch, flatted)
**npm audit summary**: 14 vulnerabilities — 7 moderate, 7 high. All have `npm audit fix` available.

### Runtime dependencies with HIGH CVEs

**axios ^1.13.2** (runtime dependency, `package.json` line 19) — installed: ~1.13.x, patched: >=1.15.2
- GHSA-3p68-rc4w-qgx5: NO_PROXY bypass → SSRF
- GHSA-w9j2-pvgh-6h63: Auth bypass via prototype pollution in `validateStatus`
- GHSA-pmwg-cvhr-8vh7: Incomplete fix for CVE-2025-62718
- GHSA-3w6x-2g7m-8v23: Invisible JSON response tampering via `parseReviver`
- GHSA-xhjh-pmcv-23jw: Null byte injection
- GHSA-445q-vr5w-6q77: CRLF injection via `blob.type`
- GHSA-m7pr-hjqh-92cm: SSRF via IP alias
- GHSA-62hf-57xw-28j9: DoS via deeply nested `toFormData`
- GHSA-pf86-5x62-jrwf: Prototype pollution gadgets (response tampering, credential injection, request hijacking)
- GHSA-fvcv-3m26-pcqx: Cloud metadata exfiltration via header injection

Note: `axios` appears in `package.json` as a `dependency` but inspection of `src/` shows **zero import statements** for it. All HTTP calls use the native `fetch()` API via `apiClient.ts` and `api/client.ts`. This is a vestigial/unused dependency.

**react-router ^7.11.0** (runtime dependency) — installed: 7.11.0, patched: >=7.12.0
- GHSA-h5cw-625j-3rxh: CSRF in server action request processing
- GHSA-2w69-qvjg-hvjx: XSS via open redirects
- GHSA-8v8x-cx79-35w7: SSR XSS in ScrollRestoration

Note: The CSRF and SSR XSS issues require server-side rendering (SSR). This app uses client-side rendering only (Vite SPA), so GHSA-h5cw-625j-3rxh and GHSA-8v8x-cx79-35w7 are not exploitable in the current deployment. The open-redirect XSS (GHSA-2w69-qvjg-hvjx) is worth patching.

### Dev-only dependencies with HIGH CVEs

**vite** (devDependency) — installed: ~7.2.4, patched: >=7.3.2
- GHSA-4w7w-66w2-5vf9: Path traversal in optimized deps `.map` handling
- GHSA-v2wj-q39q-566r: `server.fs.deny` bypass with queries
- GHSA-p9ff-h696-f583: Arbitrary file read via dev server WebSocket

These only apply when the Vite dev server is running (`npm run dev`). On a corporate LAN the dev server should not be exposed on a non-loopback interface. Risk is LOW in practice if dev server binds to 127.0.0.1 only (default).

**rollup** (devDependency, via vite) — GHSA-mw96-cpmx-2vgc: Arbitrary file write via path traversal. Build-time only.

**minimatch** (devDependency, via eslint / @typescript-eslint) — ReDoS. Linting-time only.

**picomatch** (devDependency) — ReDoS. Build-time only.

**flatted** (devDependency chain: eslint → file-entry-cache → flat-cache → flatted) — prototype pollution / DoS. Linting-time only.

### Recipe — addressing all HIGH CVEs

```bash
cd react-dashboard/frontend

# Remove unused axios (no imports in src/ — vestigial dependency)
npm uninstall axios

# Bump react-router to patched version
npm install react-router-dom@latest

# Bump vite, rollup, minimatch, picomatch, flatted (or use audit fix)
npm audit fix
```

**Run `npm audit fix` first** — it will resolve most issues automatically. After removing axios and running audit fix, re-run `npm audit` to confirm zero HIGH findings.

---

## FINDING F-5: Fetch/XHR to external origins — CLEAN

**Severity**: N/A (no issue found)
**Files**: All `fetch()` calls in `react-dashboard/frontend/src/`

Every `fetch()` call uses `API_BASE_URL` (which defaults to `/api`, a relative path) or constructs URLs from `window.location.origin` with a fixed `/health` path suffix. No hardcoded external URLs are called. The WebSocket URL is derived from `this.baseUrl` with `http` → `ws` substitution, so it also stays same-origin. No external analytics, telemetry, CDN scripts, or third-party API calls are present.

The connect-src CSP directive (`'self' http://localhost:8001 ws://localhost:8001`) correctly pins allowed connection targets. The non-localhost entries (`localhost:8001`) are dev-convenience entries that do not affect production deployments.

---

## FINDING F-6: Sensitive data in URL query parameters — CLEAN

**Severity**: N/A (no issue found)

No `useSearchParams`, `useParams`, or `history.push/navigate` calls pass sensitive values (tokens, passwords, credentials, or PII) in URL query strings. Query parameters used include: `limit` (integer), `model` (model type string), `group` (group name), `split` (train/test), `rows` (integer). These are benign filter parameters that do not constitute sensitive data.

File IDs (`file_id`, `job_id`) passed as path segments are opaque UUID-like identifiers with no intrinsic value outside the local session.

---

## FINDING F-7: default-src fallback is restrictive — INFORMATIONAL

**Severity**: N/A (no issue)
**File**: `react-dashboard/backend/middleware/security_headers.py:59`

`default-src 'self'` is set, which correctly restricts all unspecified directives (including `worker-src`, `manifest-src`, `prefetch-src`) to same-origin. This is appropriate. The explicit per-directive overrides (`script-src`, `style-src`, `img-src`, `connect-src`, `font-src`) correctly enumerate all resource types the app loads.

---

## Summary Table

| ID | Severity | Issue | Status |
|----|----------|-------|--------|
| F-1 | LOW | dangerouslySetInnerHTML with custom highlighter | No action needed (escapeHtml applied) |
| F-2 | LOW | Missing object-src, base-uri, form-action in CSP | FIXED in security_headers.py |
| F-3 | — | localStorage credential audit | Clean |
| F-4 | HIGH | npm: axios (unused, 16 CVEs), react-router (3 CVEs), vite/rollup/minimatch/picomatch/flatted (dev-only) | RECIPE provided |
| F-5 | — | External fetch/XHR origins | Clean — all same-origin |
| F-6 | — | Sensitive data in URL params | Clean |
| F-7 | — | CSP default-src fallback | Clean — 'self' is restrictive |

## TypeScript Check

```
cd react-dashboard/frontend && npx tsc --noEmit
```

Result: **PASS** — 0 errors, 0 warnings.
