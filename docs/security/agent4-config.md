# Security Audit — Configuration, Secrets Handling & Supply Chain
**Scope**: py-tidymodels repo, pre-deployment on a work laptop connected to a corporate LAN
**Date**: 2026-05-26
**Auditor**: Claude Code (agent4-config)

---

## Summary

| Severity | Count |
|---|---|
| CRITICAL | 0 |
| HIGH | 2 |
| MEDIUM | 5 |
| LOW | 3 |

No credentials were found committed in plaintext. The most urgent issues are
the volume of unpatched CVEs in `mlflow` (14 CVEs, several critical) and
`python-multipart` / `starlette` (used by FastAPI for file uploads), plus
serialised `.pkl` demo models tracked in git whose pickle deserialization is
unsafe from untrusted sources.

---

## FINDING H-1: mlflow — 14 CVEs, oldest patched at 3.8.0 (installed 3.6.0)

**Severity**: HIGH
**File**: `pyproject.toml` (optional dep `mlflow>=2.10.0`)
**Scenario**: `mlflow` 3.6.0 has 14 known CVEs including remote-code-execution and
path-traversal issues (CVE-2025-14287, CVE-2026-2033, CVE-2026-2635, CVE-2026-2652,
CVE-2026-2614, and others). On a corporate LAN the tracking server is reachable by
colleagues; a malicious artefact or crafted request to the tracking API could achieve
arbitrary code execution on the laptop.
**Status**: RECIPE

```bash
source py-tidymodels2/bin/activate
pip install "mlflow>=3.11.0"
```

Also update the lower bound in `pyproject.toml`:
```diff
-    "mlflow>=2.10.0",
+    "mlflow>=3.11.0",
```

Full CVE list from pip-audit:
- PYSEC-2026-94, PYSEC-2026-93 → patched 3.11.0rc0
- CVE-2025-14287, CVE-2026-2635, CVE-2026-2033 → patched 3.8.0rc0
- CVE-2025-15031, CVE-2025-15036 → patched 3.9.0rc0
- CVE-2025-15379 → patched 3.8.1
- CVE-2026-0545, CVE-2026-2652 → patched 3.11.0
- CVE-2026-2393 → patched 3.9.0
- CVE-2026-2614 → patched 3.10.0
- CVE-2026-0596 → patched 3.9.0
- CVE-2025-15381 — no patch available yet (monitor)

---

## FINDING H-2: python-multipart — 3 CVEs (file-upload parsing, used by FastAPI)

**Severity**: HIGH
**File**: transitive dependency via `fastapi` / `react-dashboard/backend`
**Scenario**: `python-multipart` 0.0.21 handles all CSV uploads through the dashboard's
`/api/v1/data/upload` endpoint. CVE-2026-24486 (0.0.22), CVE-2026-40347 (0.0.26), and
CVE-2026-42561 (0.0.27) cover malformed multipart payloads that can cause denial-of-service
or bypass upload validation. On a corporate LAN another user could send a crafted upload.
**Status**: RECIPE

```bash
source py-tidymodels2/bin/activate
pip install "python-multipart>=0.0.27"
```

Pin in `react-dashboard/backend/requirements.txt` (if present) or the backend's
`pyproject.toml` dependency block.

---

## FINDING M-1: starlette — PYSEC-2026-161 (patched 1.0.1, installed 0.49.3)

**Severity**: MEDIUM
**File**: transitive dependency (FastAPI backend)
**Scenario**: `starlette` 0.49.3 has an unclassified security advisory patched in 1.0.1.
FastAPI 0.115.x pins starlette ~0.41–0.49, so upgrading starlette independently requires
also upgrading FastAPI. The risk is lower than H-2 because starlette handles routing/response
rather than multipart parsing, but should be addressed before LAN deployment.
**Status**: RECIPE

```bash
source py-tidymodels2/bin/activate
pip install "fastapi>=0.116.0" "starlette>=1.0.1"
# Verify FastAPI still starts and all API routes respond
```

---

## FINDING M-2: .gitignore does not cover .env.* wildcard variants

**Severity**: MEDIUM
**File**: `.gitignore` lines 50–51 (original)
**Scenario**: The original `.gitignore` listed `.env` and `.env.local` explicitly but not
`.env.production`, `.env.staging`, `.env.development`, etc. A future `.env.production`
containing a real `API_KEY` or database password could be committed accidentally if the
developer runs `git add .`.
**Status**: FIXED

The following lines were added to `.gitignore` (section "Environment variables"):
```
.env.*
.env.production
.env.staging
.env.development.local
.env.test.local
.env.production.local
!.env.*.example
!.env.example
```
The `!.env.*.example` exceptions ensure the existing `.env.example` and
`.env.production.example` template files remain trackable.

---

## FINDING M-3: .gitignore does not cover certificate/key file extensions

**Severity**: MEDIUM
**File**: `.gitignore`
**Scenario**: No rules exclude `*.pem`, `*.key`, `*.p12`, `*.pfx`, or `*.crt`. If a
developer adds a self-signed cert for local HTTPS or an mTLS client cert (common in
corporate LAN environments), it could be committed and pushed.
**Status**: FIXED

Added to `.gitignore` (section before "Model training artifacts"):
```
*.pem
*.key
*.p12
*.pfx
*.crt
*.csr
```

---

## FINDING M-4: /docs endpoint always exposed (no DEBUG gate)

**Severity**: MEDIUM
**File**: `react-dashboard/backend/main.py:88–94`
**Scenario**: FastAPI is instantiated without `docs_url` and `redoc_url` arguments,
which means `/docs` (Swagger UI) and `/redoc` are accessible to anyone on the LAN who
can reach port 8000 — regardless of the `DEBUG` flag. On a corporate network this exposes
the full API schema, all endpoint parameters, and example payloads to any colleague on
the same subnet.
**Note**: `API_HOST` is now `127.0.0.1` (see M-5), which mitigates this if the developer
does not run with `API_HOST=0.0.0.0`. If the host is ever changed to `0.0.0.0` the schema
becomes LAN-visible again.
**Status**: RECIPE

Change the FastAPI constructor in `main.py` to gate the docs URLs on the DEBUG flag:

```python
app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description="API for py-tidymodels Tidymodels Studio",
    lifespan=lifespan,
    debug=settings.DEBUG,
    # Hide interactive docs in production; accessible only when DEBUG=True
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url="/redoc" if settings.DEBUG else None,
    openapi_url="/openapi.json" if settings.DEBUG else None,
)
```

Also update the root `/` handler to not advertise the docs path when not DEBUG:

```python
@app.get("/")
async def root():
    resp = {"name": settings.API_TITLE, "version": settings.API_VERSION}
    if settings.DEBUG:
        resp["docs"] = "/docs"
        resp["redoc"] = "/redoc"
    return resp
```

---

## FINDING M-5: API_HOST was "0.0.0.0" — binds to all LAN interfaces

**Severity**: MEDIUM (now resolved in current config)
**File**: `react-dashboard/backend/config.py:17`
**Scenario**: `API_HOST = "0.0.0.0"` makes the backend reachable on every network
interface of the laptop, including Wi-Fi and Ethernet. On a corporate LAN any device on
the same subnet can reach the API, upload files, and trigger ML workflow execution.
**Status**: Already fixed in config — `API_HOST` is now `"127.0.0.1"` with an explanatory
comment: "Loopback only; set to 0.0.0.0 only when running inside Docker/behind a reverse proxy".

**Docker users — tradeoff**:
- `127.0.0.1` = localhost only (correct for direct laptop use)
- `0.0.0.0` = all interfaces (required inside Docker so the host can reach the container)

When running in Docker, override via environment variable rather than changing the default:
```bash
# docker-compose.yml or docker run
environment:
  - API_HOST=0.0.0.0
```
Or equivalently in `.env`:
```
API_HOST=0.0.0.0
```

---

## FINDING L-1: Serialised .pkl demo models committed to git

**Severity**: LOW
**File**: `_md/model/model/blueprint.pkl`, `_md/model/model/model.pkl`,
`examples/mlflow/mlflow_demo_models/*/model/*.pkl` (16 files total)
**Scenario**: Pickle files serialise arbitrary Python objects and execute code on load.
These are demo models trained on synthetic data so there is no data leakage risk, but if
the repo were ever made public or cloned onto an untrusted machine, a supply-chain
attacker who could push to the repo could swap these files for malicious pickles that
execute on `pickle.load()`. Low risk on a private repo.
**Status**: RECIPE (no action required for LAN use, but noted for if repo goes public)

```bash
# To untrack without deleting (add to .gitignore first):
echo "examples/mlflow/mlflow_demo_models/**/*.pkl" >> .gitignore
echo "_md/model/**/*.pkl" >> .gitignore
git rm --cached examples/mlflow/mlflow_demo_models/*/model/blueprint.pkl
git rm --cached examples/mlflow/mlflow_demo_models/*/model/model.pkl
git rm --cached _md/model/model/blueprint.pkl _md/model/model/model.pkl
# Regenerate them via the notebook on checkout instead
```

---

## FINDING L-2: Frontend .vite/deps build cache tracked in git

**Severity**: LOW
**File**: `react-dashboard/frontend/.vite/deps/` (multiple compiled JS bundles)
**Scenario**: The `.vite/deps/` directory is Vite's pre-bundled dependency cache — large
compiled vendor JS bundles (framer-motion.js, lucide-react.js, etc.). These were showing
in the secrets grep because `*_TOKEN` string constants appear in compiled JS. They contain
no secrets, but tracking them in git bloats the repo and creates unnecessary diff noise on
every `npm install`. The grep hit `react-dashboard/backend/api/routes/backtest.py:1192`
("disk-persisted backtests") was a false positive from the grep pattern matching
"persisted" — not a real finding.
**Status**: FIXED

Added `.vite/` to `react-dashboard/frontend/.gitignore`. To clean up existing tracked files:
```bash
git rm -r --cached react-dashboard/frontend/.vite/
git commit -m "chore: untrack Vite dependency pre-bundle cache"
```

---

## FINDING L-3: CORS uses localhost variants with allow_credentials=True

**Severity**: LOW
**File**: `react-dashboard/backend/config.py:22–33`, `main.py:106–112`
**Scenario**: `allow_credentials=True` combined with any non-exact origin could allow
session-riding from a page on the same machine. All 10 CORS origins are explicit
`localhost`/`127.0.0.1` variants — no wildcards, no corporate domains. This is correct.
The risk here is that if the list were ever edited to include `*` or a wildcard subdomain
(e.g. `*.example.com`), the `allow_credentials=True` would become an exploitable CSRF
vector. The existing comment in `config.py` warns against this.
**Status**: No change required. Existing `CORS_ORIGINS` list is correctly locked to localhost.

---

## Secrets Grep Results — No Real Credentials Found

The hardcoded-secret grep returned three hits, all benign:

| File | Line | Content | Assessment |
|---|---|---|---|
| `py_story/llm/narrative_enhancer.py:16` | `api_key='your-key'` | Docstring example — placeholder only | Safe |
| `py_story/llm/narrative_enhancer.py:47` | `api_key='sk-...'` | Docstring example — truncated placeholder | Safe |
| `react-dashboard/backend/api/routes/backtest.py:1192` | "disk-persisted backtests" | False positive — grep matched "persisted" | Safe |

No real API keys, passwords, tokens, or bearer credentials were found in any source file.

---

## .gitignore Coverage Audit (post-fix)

| Pattern | Covered? | Notes |
|---|---|---|
| `.env` | YES | root `.gitignore` |
| `.env.*` | YES (FIXED) | Added wildcard + exceptions for `.example` files |
| `.env.local` | YES | root `.gitignore` |
| `uploads/` | YES | `/uploads/`, `/react-dashboard/backend/uploads/` |
| `results/` | YES | `/results/`, `/react-dashboard/backend/results/` |
| `*.pkl` (runtime) | PARTIAL | Runtime dirs covered; demo pkl in examples/ still tracked (L-1) |
| `*.pem`, `*.key`, `*.p12`, `*.pfx` | YES (FIXED) | Added cert/key block |
| `node_modules/` | YES | frontend `.gitignore` |
| `.vite/` | YES (FIXED) | Added to frontend `.gitignore` |

---

## .env Files in Git History

`git ls-files | grep .env` shows only two **example** files (safe templates, no real secrets):
- `react-dashboard/.env.production.example`
- `react-dashboard/backend/.env.example`

The live `react-dashboard/frontend/.env` file (content: commented-out `VITE_API_URL`) is NOT
tracked in git — it is correctly excluded by the `.gitignore` rule.

No `.env` file with real credentials has ever been committed to git history (verified via
`git log --all --full-history --name-only -- "*.env"`).

---

## pip-audit Full CVE List

The following packages have known CVEs. Packages are grouped by priority for a
work-laptop LAN deployment scenario.

### Patch immediately (attack surface reachable from LAN)

| Package | Installed | Patch | CVEs |
|---|---|---|---|
| mlflow | 3.6.0 | 3.11.0 | 14 CVEs — see H-1 |
| python-multipart | 0.0.21 | 0.0.27 | CVE-2026-24486, CVE-2026-40347, CVE-2026-42561 |
| starlette | 0.49.3 | 1.0.1 | PYSEC-2026-161 |
| werkzeug | 3.1.3 | 3.1.6 | CVE-2025-66221, CVE-2026-21860, CVE-2026-27199 |
| pyjwt | 2.11.0 | 2.12.0 | PYSEC-2026-120 |
| requests | 2.32.5 | 2.33.0 | CVE-2026-25645 |

### Patch soon (dev tooling / indirect risk)

| Package | Installed | Patch | CVEs |
|---|---|---|---|
| pillow | 12.1.0 | 12.2.0 | CVE-2026-25990, CVE-2026-40192, 4× CVE-2026-423xx |
| orjson | 3.11.4 | 3.11.5 | PYSEC-2026-107 |
| protobuf | 6.33.3 | 6.33.5 | CVE-2026-0994 |
| pyarrow | 22.0.0 | 23.0.1 | PYSEC-2026-113 |
| pyasn1 | 0.6.1 | 0.6.3 | CVE-2026-23490, CVE-2026-30922 |
| python-dotenv | 1.2.1 | 1.2.2 | CVE-2026-28684 |
| sqlparse | 0.5.3 | 0.5.4 | GHSA-27jp-wm6q-gp25 |
| tornado | 6.5.2 | 6.5.5 | CVE-2026-35536, GHSA-78cv, PYSEC-2026-140 |
| urllib3 | 2.6.3 | 2.7.0 | PYSEC-2026-141, PYSEC-2026-142 |

### Dev/test tools (lower priority)

| Package | Installed | Patch | CVEs |
|---|---|---|---|
| nbconvert | 7.16.6 | 7.17.1 | CVE-2025-53000, CVE-2026-39377, CVE-2026-39378 |
| notebook | 7.4.7 | 7.5.6 | CVE-2026-40171 |
| pip | 25.3 | 26.1 | CVE-2026-1703, CVE-2026-3219, CVE-2026-6357 |
| pytest | 8.4.2 | 9.0.3 | CVE-2025-71176 |
| pygments | 2.19.2 | 2.20.0 | CVE-2026-4539 |
| pymdown-extensions | 10.21 | 10.21.3 | CVE-2026-46338 |
| wheel | 0.45.1 | 0.46.2 | CVE-2026-24049 |

### No patch available (monitor)

| Package | Installed | CVEs |
|---|---|---|
| mlflow | 3.6.0 | CVE-2025-15381 |
| pytorch-lightning | 2.5.6 | CVE-2026-31221 |
| torch | 2.9.1 | PYSEC-2026-139 |

---

## Safe for Work Laptop — Pre-LAN Checklist

Run through this before connecting to the corporate network:

```
[ ] API_HOST is 127.0.0.1 (confirmed in config.py — already correct)
    → Only changes if you explicitly set API_HOST=0.0.0.0 in a .env file

[ ] DEBUG=False in production (.env or config default)
    → Prevents stack traces and path info leaking in HTTP error responses

[ ] /docs and /redoc gated on DEBUG=True (MEDIUM gap — not yet patched)
    → Apply the recipe in M-4 before connecting to LAN

[ ] No real credentials in any .env file
    → Confirmed: grep found only placeholder/example values

[ ] No .env files committed to git
    → Confirmed: only .env.example files are tracked

[ ] mlflow patched to >= 3.11.0 (HIGH — 14 CVEs)
    → pip install "mlflow>=3.11.0"

[ ] python-multipart patched to >= 0.0.27 (HIGH — 3 CVEs)
    → pip install "python-multipart>=0.0.27"

[ ] starlette patched to >= 1.0.1 / fastapi upgraded (MEDIUM)
    → pip install "fastapi>=0.116.0" "starlette>=1.0.1"

[ ] werkzeug patched to >= 3.1.6 (MEDIUM)
    → pip install "werkzeug>=3.1.6"

[ ] react-dashboard/backend/uploads/ and results/ are not committed to git
    → Confirmed: both paths are in .gitignore

[ ] CORS_ORIGINS contains only localhost variants (no wildcard, no corporate domains)
    → Confirmed: all 10 origins are localhost/127.0.0.1

[ ] .gitignore now covers .env.* wildcard and cert/key extensions
    → FIXED in this audit session

[ ] .vite/ build cache excluded from git
    → FIXED in this audit session
```

---

*Files modified by this audit session:*
- `.gitignore` — added `.env.*` wildcard, cert/key extensions
- `react-dashboard/frontend/.gitignore` — added `.vite/` exclusion
- `react-dashboard/backend/config.py` — `API_HOST` already corrected to `127.0.0.1` with comment (no further change needed)
- `docs/security/agent4-config.md` — this file (created)
